from __future__ import annotations

import os

from .base import Chunk, Filters, Hit, VectorStore
from .bm25 import BM25


class ChromaStore(VectorStore):
    """Persistent Chroma backend (T1). BM25 is kept in memory and rebuilt at boot."""

    def __init__(self, collection: str, dim: int) -> None:
        import chromadb

        path = os.environ.get("CHROMA_PATH", "data/generated/.chroma")
        self.client = chromadb.PersistentClient(path=path)
        self.col = self.client.get_or_create_collection(collection, metadata={"hnsw:space": "cosine"})
        self.dim = dim
        self.bm25 = BM25()
        self._rebuild_bm25()

    @staticmethod
    def _to_chunk(doc: str, meta: dict) -> Chunk:
        acl = meta.get("acl") or "all"
        return Chunk(
            chunk_id=meta["chunk_id"],
            text=doc,
            doc_id=meta["doc_id"],
            file=meta["file"],
            page=int(meta.get("page", 1)),
            doc_type=meta.get("doc_type", "doc"),
            date=meta.get("date"),
            table_label=meta.get("table_label"),
            kind=meta.get("kind", "text"),
            tenant_id=meta.get("tenant_id", "default"),
            acl=acl.split("|") if isinstance(acl, str) else list(acl),
            content_hash=meta.get("content_hash", ""),
        )

    def _flat_meta(self, chunk: Chunk) -> dict:
        meta = chunk.metadata()
        meta["acl"] = "|".join(chunk.acl)
        return {k: ("" if v is None else v) for k, v in meta.items()}

    def _rebuild_bm25(self) -> None:
        data = self.col.get(include=["documents", "metadatas"])
        for doc, meta in zip(data.get("documents", []), data.get("metadatas", []), strict=False):
            self.bm25.add(meta["chunk_id"], doc)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        self.col.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[self._flat_meta(c) for c in chunks],
            embeddings=vectors,
        )
        for chunk in chunks:
            self.bm25.add(chunk.chunk_id, chunk.text)
        return len(chunks)

    def delete_by_doc(self, doc_ids: list[str]) -> int:
        data = self.col.get(where={"doc_id": {"$in": doc_ids}}, include=["metadatas"])
        ids = [m["chunk_id"] for m in data.get("metadatas", [])]
        if ids:
            self.col.delete(ids=ids)
            for cid in ids:
                self.bm25.remove(cid)
        return len(ids)

    def delete_tenant(self, tenant_id: str) -> int:
        data = self.col.get(where={"tenant_id": tenant_id}, include=["metadatas"])
        ids = [m["chunk_id"] for m in data.get("metadatas", [])]
        if ids:
            self.col.delete(ids=ids)
            for cid in ids:
                self.bm25.remove(cid)
        return len(ids)

    def dense_search(self, vector: list[float], k: int, filters: Filters) -> list[Hit]:
        res = self.col.query(query_embeddings=[vector], n_results=max(k * 4, k))
        hits: list[Hit] = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0], strict=False
        ):
            chunk = self._to_chunk(doc, meta)
            if filters.match(chunk):
                hits.append(Hit(chunk, 1.0 - float(dist), "dense"))
        return hits[:k]

    def sparse_search(self, query: str, k: int, filters: Filters) -> list[Hit]:
        data = self.col.get(include=["documents", "metadatas"])
        lookup = {
            m["chunk_id"]: self._to_chunk(d, m)
            for d, m in zip(data.get("documents", []), data.get("metadatas", []), strict=False)
        }
        allowed = [cid for cid, chunk in lookup.items() if filters.match(chunk)]
        return [Hit(lookup[cid], score, "sparse") for cid, score in self.bm25.search(query, allowed)[:k]]

    def all_chunks(self, tenant_id: str | None = None) -> list[Chunk]:
        data = self.col.get(include=["documents", "metadatas"])
        chunks = [
            self._to_chunk(d, m)
            for d, m in zip(data.get("documents", []), data.get("metadatas", []), strict=False)
        ]
        return [c for c in chunks if tenant_id is None or c.tenant_id == tenant_id]

    def count(self, tenant_id: str | None = None) -> int:
        return len(self.all_chunks(tenant_id))
