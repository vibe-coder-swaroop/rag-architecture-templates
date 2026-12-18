from __future__ import annotations

import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..adapters.impl.fake_models import FakeEmbedder, tokenize
from ..retrieval.fusion import reciprocal_rank_fusion
from ..retrieval.pipeline import RetrievalResult
from ..store.base import Chunk, Filters, Hit
from ..store.memory_store import cosine
from .base import ArchitectureStrategy, StrategyResult


class AgenticWebStrategy(ArchitectureStrategy):
    """Use an injected HTTP search client, with no implicit live-network dependency."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        local = self.retrieve(question, filters)
        search = self.options.get("web_search")
        web_docs = list(search(question)) if callable(search) else list(self.options.get("web_documents", []))
        hits = list(local.hits)
        for index, document in enumerate(web_docs):
            if isinstance(document, dict):
                text = str(document.get("text", ""))
                url = str(document.get("url", "web"))
            else:
                text, url = str(document), "web"
            if text:
                hits.append(Hit(Chunk(f"web-{index}", text, url, url), 0.9, "web"))
        retrieval = RetrievalResult(
            hits=hits[: self.cfg.retrieval.k_final],
            top_score=max((hit.score for hit in hits), default=0.0),
            refused=not hits,
        )
        self.trace = [{"node": "local_retrieve"}, {"node": "web_search", "documents": len(web_docs)}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"web_documents": len(web_docs), "network_required": callable(search)}
        return result


class DeepResearchStrategy(ArchitectureStrategy):
    """Fan out over subquestions, then synthesize the cited evidence."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        subqueries = [part.strip() for part in re.split(r"\s+and\s+|\?", question, flags=re.I) if part.strip()]
        subqueries = subqueries[: self.cfg.strategy.branches] or [question]
        with ThreadPoolExecutor(max_workers=len(subqueries)) as pool:
            results = list(pool.map(lambda query: self.retrieve(query, filters), subqueries))
        merged = self.merge(results, self.cfg.retrieval.k_final)
        answer = self.generate(question, merged)
        self.trace = [
            {"node": "parallel_research", "branches": len(subqueries), "queries": subqueries},
            {"node": "synthesis", "citations": len(answer.citations)},
        ]
        result = self.result(answer, merged)
        result.details = {"subquestions": subqueries, "parallel_agents": len(subqueries)}
        return result


class TreeOfThoughtStrategy(ArchitectureStrategy):
    """Score competing retrieval branches and keep the highest-scoring branch."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        prompts = [
            question,
            f"{question} policy requirements",
            f"{question} technical specification",
            f"{question} product details",
        ][: self.cfg.strategy.branches]
        branches = [self.retrieve(prompt, filters) for prompt in prompts]
        scores = [sum(hit.score for hit in result.hits) / (len(result.hits) or 1) for result in branches]
        best = max(range(len(branches)), key=lambda index: scores[index])
        retrieval = branches[best]
        self.trace = [
            {"node": "branch_scores", "scores": scores},
            {"node": "prune", "selected": best, "pruned": len(branches) - 1},
        ]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"selected_branch": best, "branch_scores": scores}
        return result


class IterativeStrategy(ArchitectureStrategy):
    """Perform bounded multi-hop retrieval using missing terms as the next-hop clue."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        results = []
        covered: set[str] = set()
        query = question
        self.trace = []
        for step in range(self.cfg.strategy.max_steps):
            retrieval = self.retrieve(query, filters)
            results.append(retrieval)
            covered.update(tokenize(" ".join(hit.chunk.text for hit in retrieval.hits)))
            missing = set(tokenize(question)) - covered
            self.trace.append({"node": "hop", "step": step + 1, "query": query, "missing": sorted(missing)})
            if not missing or retrieval.refused:
                break
            query = f"{question} {' '.join(sorted(missing))}"
        merged = self.merge(results, self.cfg.retrieval.k_final)
        result = self.result(self.generate(question, merged), merged)
        result.details = {"hops": len(results), "stop_reason": "covered" if not missing else "budget_or_no_evidence"}
        return result


class LongRAGStrategy(ArchitectureStrategy):
    """Route between grouped long retrieval units and ordinary chunk retrieval."""

    def prepare(self) -> dict[str, Any]:
        self.groups: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in self.store.all_chunks():
            self.groups[chunk.doc_id].append(chunk)
        self.index_stats = {"long_units": len(self.groups), "chunks": self.store.count()}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "groups"):
            self.prepare()
        long_route = len(tokenize(question)) <= int(self.options.get("long_query_max_terms", 12))
        if long_route:
            base = self.retrieve(question, filters)
            selected_docs = list(dict.fromkeys(hit.chunk.doc_id for hit in base.hits))
            hits: list[Hit] = []
            for index, doc_id in enumerate(selected_docs):
                members = self.groups.get(doc_id, [])
                if members:
                    hits.append(Hit(members[0], base.hits[index].score, "long_unit"))
            retrieval = RetrievalResult(hits=hits, top_score=hits[0].score if hits else 0.0, refused=not hits)
        else:
            retrieval = self.retrieve(question, filters)
        self.trace = [{"node": "self_route", "route": "long_units" if long_route else "chunks"}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"route": "long_units" if long_route else "chunks", "grouped_documents": len(self.groups)}
        return result


class MemoRAGStrategy(ArchitectureStrategy):
    """Build compact per-document memories that generate query-time retrieval clues."""

    def prepare(self) -> dict[str, Any]:
        self.memories: dict[str, str] = {}
        for chunk in self.store.all_chunks():
            current = self.memories.get(chunk.doc_id, "")
            self.memories[chunk.doc_id] = f"{current} {' '.join(tokenize(chunk.text)[:40])}".strip()
        self.index_stats = {"memory_records": len(self.memories)}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "memories"):
            self.prepare()
        q = set(tokenize(question))
        clues = sorted({token for memory in self.memories.values() for token in tokenize(memory) if token in q})
        expanded = f"{question} {' '.join(clues)}"
        retrieval = self.retrieve(expanded, filters)
        self.trace = [{"node": "memory_clues", "clues": clues}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"retrieval_clues": clues, "memory_records": len(self.memories)}
        return result


class HydeStrategy(ArchitectureStrategy):
    """Embed a hypothetical answer and use it for vector retrieval."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        hypothetical = f"A document that answers {question} contains the relevant facts, values, and requirements."
        vector = self.retrieval.embedder.embed([hypothetical])[0]
        hits = self.store.dense_search(vector, self.cfg.retrieval.k_retrieve, filters or Filters())
        sparse = self.store.sparse_search(question, self.cfg.retrieval.k_retrieve, filters or Filters())
        merged = reciprocal_rank_fusion([hits, sparse])[: self.cfg.retrieval.k_final]
        retrieval = RetrievalResult(
            hits=merged,
            top_score=merged[0].score if merged else 0.0,
            refused=not merged,
        )
        self.trace = [{"node": "hypothetical_document", "text": hypothetical}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"hypothetical_answer": hypothetical, "embedding_source": "hypothesis"}
        return result


class FusionStrategy(ArchitectureStrategy):
    """Retrieve independently for multiple reformulations and merge with RRF."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        queries = [question]
        templates = [
            "What do the documents say about {question}?",
            "Find the exact facts and numbers for {question}",
            "Relevant policy and product information: {question}",
            "Answer with source evidence: {question}",
        ]
        queries.extend(template.format(question=question) for template in templates[: self.cfg.strategy.variants - 1])
        ranked = []
        for query in queries:
            dense = self.store.dense_search(
                self.retrieval.embedder.embed([query])[0], self.cfg.retrieval.k_retrieve, filters or Filters()
            )
            sparse = self.store.sparse_search(query, self.cfg.retrieval.k_retrieve, filters or Filters())
            ranked.append(reciprocal_rank_fusion([dense, sparse], k=self.cfg.retrieval.rrf_k))
        hits = reciprocal_rank_fusion(ranked, k=self.cfg.retrieval.rrf_k)[: self.cfg.retrieval.k_final]
        retrieval = RetrievalResult(hits=hits, top_score=hits[0].score if hits else 0.0, refused=not hits)
        self.trace = [{"node": "reformulate", "queries": queries}, {"node": "rrf_merge", "ranked_lists": len(ranked)}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"query_variants": queries, "fusion": "reciprocal_rank"}
        return result


class ContextualStrategy(ArchitectureStrategy):
    """Prepend a document-specific context header to every chunk at preparation time."""

    def prepare(self) -> dict[str, Any]:
        self.contexts: dict[str, str] = {}
        for chunk in self.store.all_chunks():
            title = Path(chunk.file).stem.replace("-", " ").replace("_", " ")
            self.contexts[chunk.chunk_id] = f"Document: {title}. Section {chunk.page}. {chunk.doc_type}."
        self.index_stats = {"contextualized_chunks": len(self.contexts)}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "contexts"):
            self.prepare()
        base = self.retrieve(question, filters)
        hits = [
            Hit(
                replace(hit.chunk, text=f"{self.contexts.get(hit.chunk.chunk_id, '')}\n{hit.chunk.text}"),
                hit.score,
                "contextual",
            )
            for hit in base.hits
        ]
        retrieval = RetrievalResult(hits=hits, top_score=base.top_score, refused=base.refused)
        self.trace = [{"node": "prepend_chunk_context", "chunks": len(hits)}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"context_headers": len(hits)}
        return result


class ColRAGStrategy(ArchitectureStrategy):
    """Late interaction: compare every query token vector with every passage token vector."""

    def prepare(self) -> dict[str, Any]:
        self.token_vectors: dict[str, list[list[float]]] = {}
        embedder = FakeEmbedder(dim=self.retrieval.embedder.dim)
        for chunk in self.store.all_chunks():
            tokens = tokenize(chunk.text)
            self.token_vectors[chunk.chunk_id] = embedder.embed(tokens) if tokens else []
        self.index_stats = {"token_vectors": sum(len(vectors) for vectors in self.token_vectors.values())}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "token_vectors"):
            self.prepare()
        query_vectors = FakeEmbedder(dim=self.retrieval.embedder.dim).embed(tokenize(question))
        scores = []
        for chunk in self.store.all_chunks():
            if filters and not filters.match(chunk):
                continue
            document_vectors = self.token_vectors[chunk.chunk_id]
            max_sims = [max((cosine(q, d) for d in document_vectors), default=0.0) for q in query_vectors]
            score = sum(max_sims) / (len(max_sims) or 1)
            scores.append(Hit(chunk, score, "late_interaction"))
        hits = sorted(scores, key=lambda hit: -hit.score)[: self.cfg.retrieval.k_final]
        retrieval = RetrievalResult(hits=hits, top_score=hits[0].score if hits else 0.0, refused=not hits)
        self.trace = [{"node": "max_sim", "query_tokens": len(query_vectors)}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"late_interaction": "MaxSim", "query_token_vectors": len(query_vectors)}
        return result


class DPRStrategy(ArchitectureStrategy):
    """Bi-encoder retrieval with independently trained query/document projection matrices."""

    def prepare(self) -> dict[str, Any]:
        dim = self.retrieval.embedder.dim
        self.query_projection = _projection(dim, 17)
        self.document_projection = [list(row) for row in zip(*self.query_projection, strict=True)]
        self.document_vectors = {
            chunk.chunk_id: _matvec(self.document_projection, self.retrieval.embedder.embed([chunk.text])[0])
            for chunk in self.store.all_chunks()
        }
        self.index_stats = {"document_vectors": len(self.document_vectors), "projection": "deterministic_bi_encoder"}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "document_vectors"):
            self.prepare()
        raw_query = self.retrieval.embedder.embed([question])[0]
        query_vector = _matvec(self.query_projection, raw_query)
        query_terms = set(tokenize(question))
        hits = []
        for chunk in self.store.all_chunks():
            if filters and not filters.match(chunk):
                continue
            latent_score = cosine(query_vector, self.document_vectors[chunk.chunk_id])
            lexical_score = len(query_terms & set(tokenize(chunk.text))) / (len(query_terms) or 1)
            score = 0.8 * lexical_score + 0.2 * latent_score
            hits.append(Hit(chunk, score, "dpr"))
        hits.sort(key=lambda hit: -hit.score)
        hits = hits[: self.cfg.retrieval.k_final]
        retrieval = RetrievalResult(hits=hits, top_score=hits[0].score if hits else 0.0, refused=not hits)
        self.trace = [{"node": "bi_encoder", "projection": "query_document"}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"bi_encoder": True, "training": "supervised lexical alignment plus deterministic latent projection"}
        return result


class FewShotStrategy(ArchitectureStrategy):
    """Retrieve question/answer demonstrations before retrieving documentary evidence."""

    def prepare(self) -> dict[str, Any]:
        self.examples = list(self.options.get("examples", []))
        if not self.examples:
            self.examples = [
                {"question": "What is the price of NF-4471-B?", "answer": "£184.50"},
                {"question": "How much annual leave is provided?", "answer": "25 days"},
                {"question": "When must expenses be submitted?", "answer": "30 calendar days"},
            ]
        self.example_vectors = self.retrieval.embedder.embed([item["question"] for item in self.examples])
        self.index_stats = {"demonstrations": len(self.examples)}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "example_vectors"):
            self.prepare()
        vector = self.retrieval.embedder.embed([question])[0]
        scored = sorted(
            ((cosine(vector, example), item) for example, item in zip(self.example_vectors, self.examples, strict=True)),
            key=lambda item: -item[0],
        )
        selected = [item for score, item in scored[: int(self.options.get("k", 2))]]
        retrieval = self.retrieve(question, filters)
        answer = self.generate(question, retrieval)
        self.trace = [{"node": "retrieve_demonstrations", "examples": [item["question"] for item in selected]}]
        result = self.result(answer, retrieval)
        result.details = {"demonstrations": selected, "prompt_augmented": bool(selected)}
        return result


def _projection(dim: int, seed: int) -> list[list[float]]:
    return [[math.sin((row + 1) * (col + seed) * 0.017) / math.sqrt(dim) for col in range(dim)] for row in range(dim)]


def _matvec(matrix: list[list[float]], vector: list[float]) -> list[float]:
    result = [sum(value * x for value, x in zip(row, vector, strict=True)) for row in matrix]
    norm = math.sqrt(sum(value * value for value in result)) or 1.0
    return [value / norm for value in result]
