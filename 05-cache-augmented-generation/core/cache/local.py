"""An offline, content-addressed corpus prefix cache.

This is the local stand-in for a real prefix KV cache. A production backend
holds the model's key and value tensors for the corpus prefix, so the corpus
is encoded once and every later query reuses those tensors. This one holds
the term profile of the corpus instead, and the query path is written so that
it never reads the corpus again after the build.

What is real here is the lifecycle, and it is the part that is hard to get
right: build once, reuse many times, detect a stale entry by content hash,
rebuild only what changed, and drop what was deleted.

The tokenizer comes from the offline model, because this cache stands in for
a model-side artifact. A real backend uses the model's own tokenizer.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from typing import Any

from ..adapters.impl.fake_models import tokenize
from ..ingest.chunker import approx_tokens
from ..store.base import Chunk, Hit
from .base import CacheEntry, CacheLookup, CacheReport, PrefixCache


class LocalPrefixCache(PrefixCache):
    """A deterministic, content-addressed cache of per-chunk profiles."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.entries: dict[str, CacheEntry] = {}
        self.document_frequency: Counter[str] = Counter()
        self.builds = 0
        self.refreshes = 0
        self.encodings = 0
        self.queries = 0
        self.hits = 0
        self.misses = 0
        self.stale_detected = 0
        self.last_build_seconds = 0.0
        self.prefix_hash = ""

    # -- building --------------------------------------------------------
    def _entry_for(self, chunk: Chunk) -> CacheEntry:
        counts = Counter(tokenize(chunk.text))
        return CacheEntry(
            chunk=chunk,
            content_hash=chunk.content_hash,
            terms=dict(counts),
            length=sum(counts.values()),
            tokens=approx_tokens(chunk.text),
        )

    def _reindex(self) -> None:
        self.document_frequency = Counter()
        for entry in self.entries.values():
            for term in entry.terms:
                self.document_frequency[term] += 1

    def build(self, chunks: list[Chunk]) -> CacheReport:
        """Build the cache from scratch."""
        started = time.perf_counter()
        self.entries = {}
        for chunk in chunks:
            self.entries[chunk.chunk_id] = self._entry_for(chunk)
        self._reindex()
        self.builds += 1
        self.encodings += len(self.entries)
        self.last_build_seconds = time.perf_counter() - started
        return self._report(
            CacheReport(
                built=len(self.entries),
                seconds=self.last_build_seconds,
            )
        )

    def refresh(self, chunks: list[Chunk]) -> CacheReport:
        """Rebuild only the entries whose content changed.

        This is the operation a content-addressed cache exists for: an
        unchanged document costs nothing, a changed one is rebuilt, and a
        deleted one is dropped.
        """
        started = time.perf_counter()
        incoming = {chunk.chunk_id: chunk for chunk in chunks}
        rebuilt = 0
        unchanged = 0
        for chunk_id, chunk in incoming.items():
            existing = self.entries.get(chunk_id)
            if existing is not None and existing.content_hash == chunk.content_hash:
                unchanged += 1
                continue
            self.entries[chunk_id] = self._entry_for(chunk)
            rebuilt += 1
            if existing is not None:
                self.stale_detected += 1
        removed = 0
        for chunk_id in list(self.entries):
            if chunk_id not in incoming:
                del self.entries[chunk_id]
                removed += 1
        self._reindex()
        self.refreshes += 1
        self.encodings += rebuilt
        self.last_build_seconds = time.perf_counter() - started
        return self._report(
            CacheReport(
                rebuilt=rebuilt,
                removed=removed,
                unchanged=unchanged,
                seconds=self.last_build_seconds,
            )
        )

    def invalidate(self, doc_id: str) -> int:
        """Drop every entry of one document."""
        targets = [chunk_id for chunk_id, entry in self.entries.items() if entry.doc_id == doc_id]
        for chunk_id in targets:
            del self.entries[chunk_id]
        self._reindex()
        return len(targets)

    # -- querying --------------------------------------------------------
    def _idf(self, term: str) -> float:
        total = len(self.entries) or 1
        df = self.document_frequency.get(term, 0)
        return math.log(1 + (total - df + 0.5) / (df + 0.5))

    def _score(self, entry: CacheEntry, query_terms: dict[str, int]) -> float:
        if not entry.length:
            return 0.0
        total = len(self.entries) or 1
        average = (sum(e.length for e in self.entries.values()) / total) or 1.0
        score = 0.0
        for term in query_terms:
            tf = entry.terms.get(term, 0)
            if not tf:
                continue
            denominator = tf + self.k1 * (1 - self.b + self.b * entry.length / average)
            score += self._idf(term) * (tf * (self.k1 + 1)) / denominator
        return score

    def lookup(self, question: str, limit: int = 5) -> CacheLookup:
        """Answer a query from the cached corpus."""
        self.queries += 1
        if not self.entries:
            self.misses += 1
            return CacheLookup(served_from_cache=False, notes=["cache is empty"])

        query_terms = dict(Counter(tokenize(question)))
        scored = [
            (self._score(entry, query_terms), entry)
            for entry in self.entries.values()
        ]
        scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
        hits = [Hit(entry.chunk, score, "cache") for score, entry in scored if score > 0][:limit]

        documents: list[str] = []
        for hit in hits:
            if hit.chunk.doc_id not in documents:
                documents.append(hit.chunk.doc_id)

        # The prefix hash is stable for a given selection of documents, which
        # is what lets a provider reuse its own prefix cache between queries.
        digest = hashlib.sha1()
        for hit in hits:
            digest.update(hit.chunk.content_hash.encode())
        self.prefix_hash = digest.hexdigest()[:16]

        if hits:
            self.hits += 1
        else:
            self.misses += 1
        return CacheLookup(
            hits=hits,
            documents=documents,
            prefix_hash=self.prefix_hash,
            scanned_entries=len(self.entries),
            served_from_cache=True,
        )

    def attend_all(self) -> CacheLookup:
        """Return the whole cached corpus, the way a true prefix cache would."""
        self.queries += 1
        if not self.entries:
            self.misses += 1
            return CacheLookup(served_from_cache=False, notes=["cache is empty"])
        entries = sorted(
            self.entries.values(),
            key=lambda entry: (entry.chunk.file, entry.chunk.page, entry.chunk.chunk_id),
        )
        hits = [Hit(entry.chunk, 0.0, "cache") for entry in entries]
        digest = hashlib.sha1()
        for entry in entries:
            digest.update(entry.content_hash.encode())
        self.prefix_hash = digest.hexdigest()[:16]
        self.hits += 1
        return CacheLookup(
            hits=hits,
            documents=sorted({entry.doc_id for entry in entries}),
            prefix_hash=self.prefix_hash,
            scanned_entries=len(entries),
            served_from_cache=True,
            notes=["whole cached corpus attended"],
        )

    # -- reporting -------------------------------------------------------
    def _report(self, report: CacheReport) -> CacheReport:
        report.entries = len(self.entries)
        report.documents = len({entry.doc_id for entry in self.entries.values()})
        report.tokens = sum(entry.tokens for entry in self.entries.values())
        return report

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self.entries),
            "documents": len({entry.doc_id for entry in self.entries.values()}),
            "tokens": sum(entry.tokens for entry in self.entries.values()),
            "builds": self.builds,
            "refreshes": self.refreshes,
            "encodings": self.encodings,
            "queries": self.queries,
            "hits": self.hits,
            "misses": self.misses,
            "stale_detected": self.stale_detected,
            "last_build_seconds": round(self.last_build_seconds, 4),
            "prefix_hash": self.prefix_hash,
        }
