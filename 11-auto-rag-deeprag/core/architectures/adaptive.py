from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from ..adapters.impl.fake_models import tokenize
from ..generation.guardrails import build_context
from ..generation.prompts import GRADE_SYSTEM
from ..retrieval.pipeline import RetrievalResult
from ..store.base import Filters, Hit
from .base import ArchitectureStrategy, StrategyResult


def complexity(question: str) -> str:
    low = question.lower().strip()
    if low in {"hi", "hello", "thanks", "thank you"}:
        return "direct"
    if any(word in low for word in ("compare", "explain why", "and then", "multi-hop")):
        return "complex"
    if len(tokenize(question)) >= 10 or " and " in low or "?" in question[:-1]:
        return "multi_step"
    return "simple"


class AdaptiveStrategy(ArchitectureStrategy):
    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        route = complexity(question)
        self.trace = [{"node": "complexity_router", "route": route}]
        if route == "direct":
            from ..generation.generate import Answer

            answer = Answer(text="Hello. Ask me about the supplied documents.")
            result = self.result(answer)
            result.details = {"route": route, "retrievals": 0}
            return result
        if route == "simple":
            result = self.direct(question, filters)
            result.details = {"route": route, "retrievals": 1}
            return result
        retrieval = self.retrieve(question, filters)
        self.trace.append({"node": "initial_retrieve", "chunks": retrieval.chunk_ids})
        if not retrieval.refused and route == "multi_step":
            answer = self.generate(question, retrieval)
            result = self.result(answer, retrieval)
            result.details = {"route": route, "retrievals": 1}
            return result
        return self._iterative(question, filters, retrieval, route)

    def _iterative(
        self,
        question: str,
        filters: Filters | None,
        retrieval: RetrievalResult,
        route: str,
    ) -> StrategyResult:
        results = [retrieval]
        queries = [question]
        for _ in range(self.cfg.strategy.max_steps - 1):
            missing = [token for token in tokenize(question) if not any(
                token in hit.chunk.text.lower() for result in results for hit in result.hits
            )]
            next_query = f"{question} {' '.join(missing[:4])}"
            if next_query in queries:
                break
            queries.append(next_query)
            next_result = self.retrieve(next_query, filters)
            results.append(next_result)
            self.trace.append({"node": "adaptive_retrieve", "query": next_query})
        merged = self.merge(results, self.cfg.retrieval.k_final)
        answer = self.generate(question, merged)
        result = self.result(answer, merged)
        result.details = {"route": route, "retrievals": len(results), "queries": queries}
        return result


class CorrectiveStrategy(ArchitectureStrategy):
    """Grade evidence, rewrite locally, then use a configured web fallback."""

    def _web_search(self, query: str) -> list[str]:
        fetch = self.options.get("web_fetcher")
        if callable(fetch):
            return list(fetch(query))
        return list(self.options.get("web_documents", []))

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        retrieval = self.retrieve(question, filters)
        self.trace = [{"node": "retrieve", "chunks": retrieval.chunk_ids}]
        sufficient = not retrieval.refused and retrieval.top_score >= float(
            self.options.get("quality_threshold", self.cfg.retrieval.min_score)
        )
        self.trace.append({"node": "grade", "sufficient": sufficient})
        if not sufficient:
            rewritten = f"{question} exact policy specification facts"
            retrieval = self.retrieve(rewritten, filters)
            self.trace.append({"node": "rewrite", "query": rewritten})
            sufficient = not retrieval.refused
        web_documents: list[str] = []
        if not sufficient:
            web_documents = self._web_search(question)
            self.trace.append({"node": "web_fallback", "documents": len(web_documents)})
            if web_documents:
                retrieval = RetrievalResult(
                    hits=[
                        Hit(
                            chunk=type(self.store.all_chunks()[0])(
                                chunk_id=f"web-{index}",
                                text=text,
                                doc_id=f"web-{index}",
                                file="configured-web-fallback",
                            ),
                            score=1.0,
                            source="web",
                        )
                        for index, text in enumerate(web_documents, start=1)
                    ],
                    top_score=1.0,
                )
        answer = self.generate(question, retrieval)
        result = self.result(answer, retrieval)
        result.details = {"quality": sufficient, "web_used": bool(web_documents)}
        return result


class SelfRAGStrategy(ArchitectureStrategy):
    """Explicit reflection tokens for retrieval need, relevance, and support."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        needs_retrieval = complexity(question) != "direct"
        self.trace = [{"node": "reflect", "token": "[Retrieve]" if needs_retrieval else "[NoRetrieve]"}]
        if not needs_retrieval:
            from ..generation.generate import Answer

            result = self.result(Answer(text="Hello. How can I help with the documents?"))
            result.details = {"reflection_tokens": ["[NoRetrieve]"]}
            return result
        retrieval = self.retrieve(question, filters)
        answer = self.generate(question, retrieval)
        tokens = ["[Retrieve]", "[Relevant]" if retrieval.hits else "[Irrelevant]"]
        tokens.append("[Supported]" if not answer.refused else "[Unsupported]")
        self.trace.extend({"node": "reflect", "token": token} for token in tokens[1:])
        result = self.result(answer, retrieval)
        result.details = {"reflection_tokens": tokens}
        return result


class SpeculativeStrategy(ArchitectureStrategy):
    """Draft once and verify cited claims against the retrieved evidence."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        retrieval = self.retrieve(question, filters)
        draft = self.generate(question, retrieval)
        self.trace = [{"node": "cheap_drafter", "refused": draft.refused}]
        accepted = not draft.refused and all(
            any(
                citation.chunk_id == hit.chunk.chunk_id
                for hit in retrieval.hits
            )
            for citation in draft.citations
        )
        self.trace.append({"node": "verifier", "accepted": accepted})
        if not accepted and retrieval.hits:
            retrieval = self.retrieve(question, filters, rerank=True, k_final=2)
            draft = self.generate(question, retrieval)
        result = self.result(draft, retrieval)
        result.details = {"draft_accepted": accepted, "verification": "citation_evidence_match"}
        return result


class FlareStrategy(ArchitectureStrategy):
    """Generate low-confidence spans first and retrieve when confidence drops."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        initial = self.retrieve(question, filters, k_final=1)
        answer = self.generate(question, initial)
        self.trace = [{"node": "initial_sentence", "confidence": initial.top_score}]
        threshold = float(self.options.get("confidence_threshold", self.cfg.retrieval.min_score))
        low_confidence = answer.refused or initial.top_score < threshold
        retrieval = initial
        if low_confidence:
            retrieval = self.retrieve(question, filters, mode="hybrid", rerank=True)
            self.trace.append({"node": "active_retrieve", "trigger": "low_confidence"})
            answer = self.generate(question, retrieval)
        result = self.result(answer, retrieval)
        result.details = {"triggered": low_confidence, "threshold": threshold}
        return result


class AutoRAGStrategy(ArchitectureStrategy):
    """Decide after every retrieval whether evidence is sufficient or another hop is needed."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        results: list[RetrievalResult] = []
        self.trace = []
        for step in range(self.cfg.strategy.max_steps):
            query = question if step == 0 else f"{question} step {step + 1} supporting details"
            retrieval = self.retrieve(query, filters)
            results.append(retrieval)
            context, _, _ = build_context(retrieval.hits)
            grade = self.generator.llm.complete(
                GRADE_SYSTEM.format(context=context),
                [{"role": "user", "content": question}],
                max_tokens=80,
            )
            try:
                data = json.loads(grade.text)
            except json.JSONDecodeError:
                data = {"sufficient": bool(retrieval.hits), "missing": "invalid grader response"}
            action = "answer" if data.get("sufficient") else "retrieve"
            if step + 1 == self.cfg.strategy.max_steps:
                action = "answer"
            self.trace.append({"node": "retrieve_or_reason", "step": step + 1, "action": action})
            if action == "answer":
                break
        merged = self.merge(results, self.cfg.retrieval.k_final)
        result = self.result(self.generate(question, merged), merged)
        result.details = {"decisions": len(self.trace)}
        return result


class AstuteStrategy(ArchitectureStrategy):
    """Use parametric knowledge only as a marked fallback when documents disagree or are absent."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        retrieval = self.retrieve(question, filters)
        answer = self.generate(question, retrieval)
        conflicts = _conflicting_values(retrieval)
        self.trace = [{"node": "source_reconciliation", "conflicts": conflicts}]
        result = self.result(answer, retrieval)
        result.details = {
            "retrieved_source": "corpus" if retrieval.hits else "none",
            "parametric_fallback": False,
            "conflicts": conflicts,
            "policy": "retrieved evidence takes precedence; unsupported parametric answers are refused",
        }
        return result


class CoRAGStrategy(ArchitectureStrategy):
    """Build a retrieval chain whose length is bounded by the configured budget."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        terms = [part.strip() for part in re.split(r"\s+and\s+|\?", question, flags=re.I) if part.strip()]
        queries = terms or [question]
        results = []
        self.trace = []
        for index in range(self.cfg.strategy.max_steps):
            query = queries[index % len(queries)]
            results.append(self.retrieve(query, filters))
            self.trace.append({"node": "chain_retrieve", "position": index, "query": query})
        merged = self.merge(results, self.cfg.retrieval.k_final)
        result = self.result(self.generate(question, merged), merged)
        result.details = {"chain_length": len(results)}
        return result


class RQRAGStrategy(ArchitectureStrategy):
    """Rewrite a query into atomic, answer-seeking subqueries before retrieval."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        rewritten = re.sub(r"\b(it|that|this|they)\b", "the referenced policy", question, flags=re.I)
        subqueries = [part.strip() for part in re.split(r"\s+and\s+", rewritten, flags=re.I) if part.strip()]
        self.trace = [{"node": "rewrite_token", "token": "[RQ]", "queries": subqueries}]
        results = [self.retrieve(query, filters) for query in subqueries]
        merged = self.merge(results, self.cfg.retrieval.k_final)
        result = self.result(self.generate(question, merged), merged)
        result.details = {"rewritten_query": rewritten, "subqueries": subqueries}
        return result


class ReFragStrategy(ArchitectureStrategy):
    """Retrieve compressed chunk signatures and expand only selected evidence."""

    def prepare(self) -> dict[str, Any]:
        self.compressed = {
            chunk.chunk_id: " ".join(tokenize(chunk.text))
            for chunk in self.store.all_chunks()
        }
        self.index_stats = {"chunks": len(self.compressed), "compressed_signatures": len(self.compressed)}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        candidate_limit = int(self.options.get("candidate_limit", 12))
        compressed = self.retrieve(question, filters, k_final=candidate_limit)
        expansion_budget = int(self.options.get("expansion_budget", self.cfg.retrieval.k_final))
        selected = sorted(compressed.hits, key=lambda hit: -hit.score)[:expansion_budget]
        expanded = RetrievalResult(
            hits=selected,
            top_score=selected[0].score if selected else 0.0,
            refused=not selected or (selected[0].score < self.cfg.retrieval.min_score),
            stages={"compressed_candidates": len(compressed.hits), "expanded": len(selected)},
        )
        if expanded.refused:
            expanded.hits = []
        self.trace = [{"node": "policy_expand", "expanded": expanded.chunk_ids}]
        result = self.result(self.generate(question, expanded), expanded)
        result.details = {"candidate_chunks": len(compressed.hits), "expanded_chunks": len(selected)}
        return result


def _conflicting_values(retrieval: RetrievalResult) -> list[dict[str, Any]]:
    values: dict[str, set[str]] = defaultdict(set)
    for hit in retrieval.hits:
        for value in re.findall(r"(?:£|\$|€)\d+(?:\.\d+)?|\b\d+(?:\.\d+)?\s*(?:days|years|bar|kg)", hit.chunk.text, re.I):
            subject = " ".join(tokenize(hit.chunk.text)[:4])
            values[subject].add(value)
    return [{"subject": subject, "values": sorted(items)} for subject, items in values.items() if len(items) > 1]
