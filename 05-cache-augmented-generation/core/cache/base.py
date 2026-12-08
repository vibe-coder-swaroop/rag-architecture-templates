"""Contracts for the corpus prefix cache.

Cache-augmented generation replaces query-time retrieval with index-time
encoding: the corpus is processed once, and every later query reuses that
processed form instead of doing the work again.

The hard part of that architecture is not the encoding, it is the lifecycle.
A cache that is never invalidated serves stale answers; a cache that is
rebuilt on every query is not a cache. This module is the interface that
lifecycle is written against, so a real prefix KV backend can be dropped in
without touching the pipeline around it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..store.base import Chunk, Hit


@dataclass
class CacheEntry:
    """The precomputed state of one chunk of the corpus.

    The chunk itself is kept alongside the derived profile, because the
    generator needs the original metadata to build citations.
    """

    chunk: Chunk
    content_hash: str
    terms: dict[str, int] = field(default_factory=dict)
    length: int = 0
    tokens: int = 0

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id


@dataclass
class CacheLookup:
    """What a query got out of the cache."""

    hits: list[Hit] = field(default_factory=list)
    documents: list[str] = field(default_factory=list)
    prefix_hash: str = ""
    scanned_entries: int = 0
    served_from_cache: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class CacheReport:
    """The outcome of building or refreshing the cache."""

    built: int = 0
    rebuilt: int = 0
    removed: int = 0
    unchanged: int = 0
    entries: int = 0
    documents: int = 0
    tokens: int = 0
    seconds: float = 0.0


class PrefixCache(ABC):
    """A precomputed representation of the corpus.

    In production this holds the model's key/value tensors for the corpus
    prefix, so that a query attends over the corpus without the corpus being
    encoded again. The offline implementation holds the deterministic profile
    of the corpus instead, and the query path is written so that it never
    reads the corpus again once the cache is built.
    """

    @abstractmethod
    def build(self, chunks: list[Chunk]) -> CacheReport:
        """Build the cache from the whole corpus."""

    @abstractmethod
    def refresh(self, chunks: list[Chunk]) -> CacheReport:
        """Rebuild only the entries whose content changed."""

    @abstractmethod
    def lookup(self, question: str, limit: int = 5) -> CacheLookup:
        """Answer a query from the cached corpus."""

    @abstractmethod
    def invalidate(self, doc_id: str) -> int:
        """Drop every entry of one document."""

    @abstractmethod
    def stats(self) -> dict[str, Any]:
        """Report what the cache is holding and how it has been used."""
