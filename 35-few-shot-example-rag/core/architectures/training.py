from __future__ import annotations

from typing import Any

from ..adapters.impl.fake_models import tokenize
from ..retrieval.pipeline import RetrievalResult
from ..store.base import Filters, Hit
from .base import ArchitectureStrategy, StrategyResult


class LearnedRetrievalStrategy(ArchitectureStrategy):
    """A tiny trainable retriever used to make REALM/DPR-style learning executable offline."""

    algorithm = "realm"

    def prepare(self) -> dict[str, Any]:
        documents = [set(tokenize(chunk.text)) for chunk in self.store.all_chunks()]
        vocabulary = sorted({word for document in documents for word in document})
        self.weights = {word: 1.0 for word in vocabulary}
        examples = self.options.get("training_examples", [])
        if not examples:
            examples = _default_training_examples()
        epochs = int(self.options.get("epochs", 5))
        learning_rate = float(self.options.get("learning_rate", 0.1))
        for _ in range(epochs):
            for example in examples:
                expected = set(tokenize(str(example.get("document", ""))))
                for word in tokenize(str(example.get("question", ""))):
                    if word in self.weights:
                        self.weights[word] += learning_rate if word in expected else -learning_rate * 0.1
                        self.weights[word] = max(0.1, self.weights[word])
        self.index_stats = {"trained_terms": len(self.weights), "epochs": epochs, "examples": len(examples)}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "weights"):
            self.prepare()
        query = tokenize(question)
        hits = []
        for chunk in self.store.all_chunks():
            if filters and not filters.match(chunk):
                continue
            words = set(tokenize(chunk.text))
            score = sum(self.weights.get(word, 0.5) for word in query if word in words) / (len(query) or 1)
            hits.append(Hit(chunk, score, "learned_retriever"))
        hits.sort(key=lambda hit: -hit.score)
        hits = hits[: self.cfg.retrieval.k_final]
        retrieval = RetrievalResult(hits=hits, top_score=hits[0].score if hits else 0.0, refused=not hits)
        self.trace = [{"node": "trained_retrieval", "algorithm": self.algorithm}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"algorithm": self.algorithm, "training_examples": self.index_stats.get("examples", 0)}
        return result


class RetroStrategy(ArchitectureStrategy):
    """Retrieve neighbours per prompt segment and expose them as cross-attention blocks."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        segment_size = int(self.options.get("segment_tokens", 6))
        words = question.split()
        segments = [" ".join(words[index:index + segment_size]) for index in range(0, len(words), segment_size)] or [question]
        neighbours = [self.retrieve(segment, filters, k_final=2) for segment in segments]
        merged = self.merge(neighbours, self.cfg.retrieval.k_final)
        answer = self.generate(question, merged)
        self.trace = [{"node": "chunked_cross_attention", "segments": len(segments), "neighbours": len(merged.hits)}]
        result = self.result(answer, merged)
        result.details = {"segments": segments, "cross_attention_blocks": [{"segment": segment, "neighbours": result.chunk_ids} for segment, result in zip(segments, neighbours, strict=True)]}
        return result


class AtlasStrategy(LearnedRetrievalStrategy):
    algorithm = "atlas_joint_contriever_fid"

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        result = super().run(question, filters)
        result.architecture = self.kind
        result.trace.append({"node": "fusion_in_decoder", "passages": len(result.retrieved)})
        result.details["fusion"] = "independent passage encoding followed by decoder fusion"
        return result


class FusionInDecoderStrategy(ArchitectureStrategy):
    """Keep passage encodings separate until the final generation/fusion step."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        retrieval = self.retrieve(question, filters, k_final=self.cfg.retrieval.k_final)
        encoded = [
            {"chunk_id": hit.chunk.chunk_id, "encoding_tokens": len(tokenize(hit.chunk.text)), "score": hit.score}
            for hit in retrieval.hits
        ]
        answer = self.generate(question, retrieval)
        self.trace = [{"node": "encode_passages_separately", "passages": len(encoded)}, {"node": "fuse_decoder"}]
        result = self.result(answer, retrieval)
        result.details = {"passage_encodings": encoded, "early_concatenation": False}
        return result


class RAFTStrategy(LearnedRetrievalStrategy):
    algorithm = "raft_oracle_fine_tuning"

    def prepare(self) -> dict[str, Any]:
        stats = super().prepare()
        stats["oracle_documents"] = stats["examples"]
        stats["distractor_documents"] = int(self.options.get("distractors", 1))
        self.index_stats = stats
        return stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        result = super().run(question, filters)
        result.architecture = self.kind
        result.trace.append({"node": "oracle_evidence_preference", "distractors": self.index_stats["distractor_documents"]})
        result.details["oracle_training"] = True
        return result


class SearchR1Strategy(ArchitectureStrategy):
    """Interleave explicit think/search decisions with budgeted retrieval."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        results = []
        self.trace = []
        for step in range(self.cfg.strategy.max_steps):
            query = question if step == 0 else f"{question} missing supporting evidence"
            self.trace.append({"node": "think", "token": "<think>", "step": step + 1})
            retrieval = self.retrieve(query, filters)
            results.append(retrieval)
            self.trace.append({"node": "search", "token": "<search>", "query": query})
            if retrieval.hits and retrieval.top_score >= self.cfg.retrieval.min_score:
                break
        merged = self.merge(results, self.cfg.retrieval.k_final)
        answer = self.generate(question, merged)
        self.trace.append({"node": "answer", "token": "<answer>"})
        result = self.result(answer, merged)
        result.details = {"reasoning_search_tokens": True, "search_calls": len(results)}
        return result


class WebGPTStrategy(ArchitectureStrategy):
    """A constrained browser action loop with an injectable page source."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        actions = ["SEARCH", "FIND", "QUOTE"]
        browser = self.options.get("browser")
        observations = list(browser(actions, question)) if callable(browser) else []
        retrieval = self.retrieve(question, filters)
        answer = self.generate(question, retrieval)
        self.trace = [{"node": "browser_action", "action": action, "allowed": True} for action in actions]
        result = self.result(answer, retrieval)
        result.details = {"actions": actions, "observations": observations, "rlhf_checkpoint_required": False}
        return result


def _default_training_examples() -> list[dict[str, str]]:
    return [
        {"question": "product price valve", "document": "NF-4471-B list price £184.50"},
        {"question": "annual leave employees", "document": "Full-time employees receive 25 days annual leave"},
        {"question": "security incident report", "document": "Security incidents must be reported within one hour"},
        {"question": "calibration approval", "document": "Level 2 certification approves calibration"},
        {"question": "return refund", "document": "Approved returns refunded within five working days"},
    ]
