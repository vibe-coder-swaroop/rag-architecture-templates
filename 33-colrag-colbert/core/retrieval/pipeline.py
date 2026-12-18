from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..adapters.base import Embedder, Reranker
from ..config.schema import AppConfig
from ..store.base import Filters, Hit, VectorStore
from .fusion import normalise, reciprocal_rank_fusion

NUMERIC_RE = re.compile(r"(\d[\d,\.]*|£|\$|€|kg|mm|%)")


@dataclass
class RetrievalResult:
    hits: list[Hit] = field(default_factory=list)
    stages: dict[str, int] = field(default_factory=dict)
    top_score: float = 0.0
    refused: bool = False

    @property
    def chunk_ids(self) -> list[str]:
        return [h.chunk.chunk_id for h in self.hits]


class RetrievalPipeline:
    def __init__(self, cfg: AppConfig, store: VectorStore, embedder: Embedder, reranker: Reranker | None) -> None:
        self.cfg = cfg
        self.store = store
        self.embedder = embedder
        self.reranker = reranker

    def retrieve(self, query: str, filters: Filters | None = None, overrides: dict | None = None) -> RetrievalResult:
        r = self.cfg.retrieval
        o = overrides or {}
        mode = o.get("mode", r.mode)
        use_rerank = o.get("rerank", r.rerank) and self.reranker is not None
        k_retrieve = int(o.get("k_retrieve", r.k_retrieve))
        k_final = int(o.get("k_final", r.k_final))
        min_score = float(o.get("min_score", r.min_score))
        filters = filters or Filters()

        result = RetrievalResult()
        vector = self.embedder.embed([query])[0]
        dense = self.store.dense_search(vector, k_retrieve, filters)
        result.stages["dense"] = len(dense)

        if mode == "hybrid":
            sparse = self.store.sparse_search(query, k_retrieve, filters)
            result.stages["sparse"] = len(sparse)
            candidates = reciprocal_rank_fusion([dense, sparse], k=r.rrf_k)
        else:
            candidates = normalise(dense)
        result.stages["fused"] = len(candidates)

        candidates = candidates[: max(k_retrieve, k_final)]

        reranker = self.reranker
        if use_rerank and candidates and reranker is not None:
            scores = reranker.score(query, [h.chunk.text for h in candidates])
            candidates = [Hit(h.chunk, float(s), "rerank") for h, s in zip(candidates, scores, strict=True)]
            candidates.sort(key=lambda h: -h.score)
            result.stages["rerank"] = len(candidates)
        else:
            candidates = normalise(candidates)

        boost = float(o.get("numeric_boost_tables", r.numeric_boost_tables))
        if boost and NUMERIC_RE.search(query):
            candidates = [
                Hit(h.chunk, h.score * (1 + boost) if h.chunk.kind == "table" else h.score, h.source)
                for h in candidates
            ]
            candidates.sort(key=lambda h: -h.score)

        top = candidates[:k_final]
        result.hits = top
        result.top_score = top[0].score if top else 0.0
        result.refused = (not top) or result.top_score < min_score
        if result.refused:
            result.hits = []
        return result
