from __future__ import annotations

import os

from .base import Chunk, Filters, Hit, VectorStore
from .bm25 import BM25


class QdrantStore(VectorStore):
    """Qdrant backend (T2-T8). Tenant isolation uses one collection per tenant."""

    def __init__(self, collection: str, dim: int) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.http import models as qm

        self.qm = qm
        self.collection = collection
        self.dim = dim
        url = os.environ.get("QDRANT_URL", "http://localhost:6333")
        self.client = QdrantClient(url=url)
        existing = {c.name for c in self.client.get_collections().collections}
        if collection not in existing:
            self.client.create_collection(
                collection_name=collection,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )
        self.bm25 = BM25()
        for chunk in self.all_chunks():
            self.bm25.add(chunk.chunk_id, chunk.text)

    @staticmethod
    def _point_id(chunk_id: str) -> int:
        import hashlib

        return int(hashlib.sha1(chunk_id.encode()).hexdigest()[:15], 16)

    @staticmethod
    def _to_chunk(payload: dict) -> Chunk:
        return Chunk(
            chunk_id=payload["chunk_id"],
            text=payload["text"],
            doc_id=payload["doc_id"],
            file=payload["file"],
            page=int(payload.get("page", 1)),
            doc_type=payload.get("doc_type", "doc"),
            date=payload.get("date"),
            table_label=payload.get("table_label"),
            kind=payload.get("kind", "text"),
            tenant_id=payload.get("tenant_id", "default"),
            acl=payload.get("acl", ["all"]),
            content_hash=payload.get("content_hash", ""),
        )

    def _qfilter(self, filters: Filters):
        must = []
        if filters.tenant_id:
            must.append(self.qm.FieldCondition(key="tenant_id", match=self.qm.MatchValue(value=filters.tenant_id)))
        if filters.doc_type:
            must.append(self.qm.FieldCondition(key="doc_type", match=self.qm.MatchValue(value=filters.doc_type)))
        if filters.kind:
            must.append(self.qm.FieldCondition(key="kind", match=self.qm.MatchValue(value=filters.kind)))
        return self.qm.Filter(must=must) if must else None

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            payload = chunk.metadata() | {"text": chunk.text}
            points.append(self.qm.PointStruct(id=self._point_id(chunk.chunk_id), vector=vector, payload=payload))
            self.bm25.add(chunk.chunk_id, chunk.text)
        self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def delete_by_doc(self, doc_ids: list[str]) -> int:
        removed = [c for c in self.all_chunks() if c.doc_id in set(doc_ids)]
        if removed:
            self.client.delete(
                collection_name=self.collection,
                points_selector=self.qm.PointIdsList(ids=[self._point_id(c.chunk_id) for c in removed]),
            )
            for chunk in removed:
                self.bm25.remove(chunk.chunk_id)
        return len(removed)

    def delete_tenant(self, tenant_id: str) -> int:
        removed = [c for c in self.all_chunks(tenant_id) for _ in [0]]
        if removed:
            self.client.delete(
                collection_name=self.collection,
                points_selector=self.qm.FilterSelector(filter=self._qfilter(Filters(tenant_id=tenant_id))),
            )
            for chunk in removed:
                self.bm25.remove(chunk.chunk_id)
        return len(removed)

    def dense_search(self, vector: list[float], k: int, filters: Filters) -> list[Hit]:
        res = self.client.search(
            collection_name=self.collection,
            query_vector=vector,
            limit=max(k * 2, k),
            query_filter=self._qfilter(filters),
        )
        hits = []
        for point in res:
            chunk = self._to_chunk(point.payload)
            if filters.match(chunk):
                hits.append(Hit(chunk, float(point.score), "dense"))
        return hits[:k]

    def sparse_search(self, query: str, k: int, filters: Filters) -> list[Hit]:
        lookup = {c.chunk_id: c for c in self.all_chunks() if filters.match(c)}
        scored = self.bm25.search(query, list(lookup))
        return [Hit(lookup[cid], score, "sparse") for cid, score in scored[:k]]

    def all_chunks(self, tenant_id: str | None = None) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                limit=512,
                offset=offset,
                with_payload=True,
                scroll_filter=self._qfilter(Filters(tenant_id=tenant_id)) if tenant_id else None,
            )
            chunks.extend(self._to_chunk(p.payload) for p in points)
            if offset is None:
                break
        return chunks

    def count(self, tenant_id: str | None = None) -> int:
        return len(self.all_chunks(tenant_id))
