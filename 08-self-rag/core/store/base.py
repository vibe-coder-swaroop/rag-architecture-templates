from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    chunk_id: str
    text: str
    doc_id: str
    file: str
    page: int = 1
    doc_type: str = "doc"
    date: str | None = None
    table_label: str | None = None
    kind: str = "text"  # text | table | scan | figure
    tenant_id: str = "default"
    acl: list[str] = field(default_factory=lambda: ["all"])
    content_hash: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def metadata(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "file": self.file,
            "page": self.page,
            "doc_type": self.doc_type,
            "date": self.date,
            "table_label": self.table_label,
            "kind": self.kind,
            "tenant_id": self.tenant_id,
            "acl": self.acl,
            "content_hash": self.content_hash,
        }


@dataclass
class Hit:
    chunk: Chunk
    score: float
    source: str = "dense"


@dataclass
class Filters:
    doc_type: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    tenant_id: str | None = None
    roles: list[str] | None = None
    kind: str | None = None

    def match(self, chunk: Chunk) -> bool:
        if self.tenant_id is not None and chunk.tenant_id != self.tenant_id:
            return False
        if self.doc_type and chunk.doc_type != self.doc_type:
            return False
        if self.kind and chunk.kind != self.kind:
            return False
        if self.date_from and (chunk.date or "") < self.date_from:
            return False
        if self.date_to and (chunk.date or "9999") > self.date_to:
            return False
        if self.roles is not None:
            allowed = set(chunk.acl)
            if "all" not in allowed and not allowed & set(self.roles):
                return False
        return True


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int: ...

    @abstractmethod
    def delete_by_doc(self, doc_ids: list[str]) -> int: ...

    @abstractmethod
    def delete_tenant(self, tenant_id: str) -> int: ...

    @abstractmethod
    def dense_search(self, vector: list[float], k: int, filters: Filters) -> list[Hit]: ...

    @abstractmethod
    def sparse_search(self, query: str, k: int, filters: Filters) -> list[Hit]: ...

    @abstractmethod
    def all_chunks(self, tenant_id: str | None = None) -> list[Chunk]: ...

    @abstractmethod
    def count(self, tenant_id: str | None = None) -> int: ...


def build_store(kind: str, collection: str, dim: int) -> VectorStore:
    if kind == "memory":
        from .memory_store import MemoryStore

        return MemoryStore(collection, dim)
    if kind == "chroma":
        from .chroma_store import ChromaStore

        return ChromaStore(collection, dim)
    if kind == "qdrant":
        from .qdrant_store import QdrantStore

        return QdrantStore(collection, dim)
    raise ValueError(f"unknown store {kind!r}")
