from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..config.schema import AppConfig
from ..generation.generate import Answer, Generator
from ..retrieval.pipeline import RetrievalPipeline, RetrievalResult
from ..store.base import Filters, Hit, VectorStore


@dataclass
class StrategyResult:
    answer: Answer
    architecture: str
    trace: list[dict[str, Any]] = field(default_factory=list)
    retrieved: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.answer.to_dict() | {
            "architecture": self.architecture,
            "steps": self.trace,
            "details": self.details,
        }


class ArchitectureStrategy(ABC):
    """A composable RAG strategy over retrieval, generation, and a vector store."""

    def __init__(self, cfg: AppConfig, retrieval: RetrievalPipeline, generator: Generator) -> None:
        self.cfg = cfg
        self.retrieval = retrieval
        self.generator = generator
        self.store: VectorStore = retrieval.store
        self.kind = cfg.strategy.kind
        self.options = cfg.strategy.options
        self.trace: list[dict[str, Any]] = []
        self.index_stats: dict[str, Any] = {}

    def prepare(self) -> dict[str, Any]:
        self.index_stats = {"chunks": self.store.count(), "strategy": self.kind}
        return self.index_stats

    def describe(self) -> dict[str, Any]:
        return {"strategy": self.kind, "index": self.index_stats, "options": self.options}

    @abstractmethod
    def run(self, question: str, filters: Filters | None = None) -> StrategyResult: ...

    def retrieve(
        self,
        query: str,
        filters: Filters | None = None,
        **overrides: Any,
    ) -> RetrievalResult:
        return self.retrieval.retrieve(query, filters, overrides or None)

    def generate(self, question: str, retrieval: RetrievalResult) -> Answer:
        return self.generator.generate(question, retrieval)

    def result(self, answer: Answer, retrieval: RetrievalResult | None = None) -> StrategyResult:
        return StrategyResult(
            answer=answer,
            architecture=self.kind,
            trace=list(self.trace),
            retrieved=list(retrieval.chunk_ids) if retrieval else [],
        )

    @staticmethod
    def merge(results: list[RetrievalResult], limit: int) -> RetrievalResult:
        """Merge ranked lists with reciprocal rank fusion and preserve provenance."""
        scores: dict[str, float] = {}
        hits: dict[str, Hit] = {}
        stages: dict[str, int] = {}
        for result in results:
            for key, value in result.stages.items():
                stages[key] = stages.get(key, 0) + value
            for rank, hit in enumerate(result.hits, start=1):
                chunk_id = hit.chunk.chunk_id
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (60 + rank)
                hits[chunk_id] = hit
        ordered = sorted(hits.values(), key=lambda hit: -scores[hit.chunk.chunk_id])[:limit]
        fused = [Hit(hit.chunk, scores[hit.chunk.chunk_id], "strategy_rrf") for hit in ordered]
        return RetrievalResult(
            hits=fused,
            stages=stages | {"strategy_fused": len(fused)},
            top_score=fused[0].score if fused else 0.0,
            refused=not fused,
        )

    def direct(self, question: str, filters: Filters | None = None) -> StrategyResult:
        retrieval = self.retrieve(question, filters)
        return self.result(self.generate(question, retrieval), retrieval)


class BaselineStrategy(ArchitectureStrategy):
    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        self.trace = [{"node": "retrieve"}, {"node": "generate"}]
        return self.direct(question, filters)
