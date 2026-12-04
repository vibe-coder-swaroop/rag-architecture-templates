"""Typed data structures exchanged between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """A raw document straight out of a loader."""

    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """A slice of a document, ready to be embedded."""

    id: str
    text: str
    source: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    """A retrieved chunk together with its similarity score."""

    chunk: Chunk
    score: float


@dataclass
class Citation:
    """A source reference attached to the generated answer."""

    index: int
    source: str
    snippet: str
    score: float


@dataclass
class RAGResponse:
    """The full answer payload returned to callers."""

    question: str
    answer: str
    citations: list[Citation] = field(default_factory=list)
    model: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)
    used_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": [
                {
                    "index": c.index,
                    "source": c.source,
                    "snippet": c.snippet,
                    "score": round(c.score, 6),
                }
                for c in self.citations
            ],
            "model": self.model,
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
            "used_fallback": self.used_fallback,
        }


@dataclass
class IngestReport:
    """Summary of one indexing run."""

    documents: int = 0
    chunks: int = 0
    skipped: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    store_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "documents": self.documents,
            "chunks": self.chunks,
            "skipped": self.skipped,
            "duration_ms": round(self.duration_ms, 2),
            "store_count": self.store_count,
        }
