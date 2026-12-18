from __future__ import annotations

import math

from .base import Chunk, Filters, Hit, VectorStore
from .bm25 import BM25


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class MemoryStore(VectorStore):
    """Pure-python store: default backend, used by every test."""

    def __init__(self, collection: str, dim: int) -> None:
        self.collection = collection
        self.dim = dim
        self.chunks: dict[str, Chunk] = {}
        self.vectors: dict[str, list[float]] = {}
        self.bm25 = BM25()

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        for chunk, vector in zip(chunks, vectors, strict=True):
            self.chunks[chunk.chunk_id] = chunk
            self.vectors[chunk.chunk_id] = vector
            self.bm25.add(chunk.chunk_id, chunk.text)
        return len(chunks)

    def delete_by_doc(self, doc_ids: list[str]) -> int:
        targets = [cid for cid, c in self.chunks.items() if c.doc_id in set(doc_ids)]
        for cid in targets:
            self.chunks.pop(cid, None)
            self.vectors.pop(cid, None)
            self.bm25.remove(cid)
        return len(targets)

    def delete_tenant(self, tenant_id: str) -> int:
        targets = [cid for cid, c in self.chunks.items() if c.tenant_id == tenant_id]
        for cid in targets:
            self.chunks.pop(cid, None)
            self.vectors.pop(cid, None)
            self.bm25.remove(cid)
        return len(targets)

    def _candidates(self, filters: Filters) -> list[str]:
        return [cid for cid, chunk in self.chunks.items() if filters.match(chunk)]

    def dense_search(self, vector: list[float], k: int, filters: Filters) -> list[Hit]:
        hits = [
            Hit(self.chunks[cid], cosine(vector, self.vectors[cid]), "dense")
            for cid in self._candidates(filters)
        ]
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def sparse_search(self, query: str, k: int, filters: Filters) -> list[Hit]:
        candidates = self._candidates(filters)
        scored = self.bm25.search(query, candidates)
        return [Hit(self.chunks[cid], score, "sparse") for cid, score in scored[:k]]

    def all_chunks(self, tenant_id: str | None = None) -> list[Chunk]:
        return [c for c in self.chunks.values() if tenant_id is None or c.tenant_id == tenant_id]

    def count(self, tenant_id: str | None = None) -> int:
        return len(self.all_chunks(tenant_id))
