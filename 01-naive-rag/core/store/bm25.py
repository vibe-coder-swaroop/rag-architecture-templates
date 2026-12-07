"""Tiny BM25 implementation so sparse retrieval needs no external service."""

from __future__ import annotations

import math
from collections import Counter

from ..adapters.impl.fake_models import tokenize


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: dict[str, Counter] = {}
        self.lengths: dict[str, int] = {}
        self.df: Counter = Counter()

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self.docs:
            self.remove(doc_id)
        tokens = tokenize(text)
        counts = Counter(tokens)
        self.docs[doc_id] = counts
        self.lengths[doc_id] = len(tokens)
        for term in counts:
            self.df[term] += 1

    def remove(self, doc_id: str) -> None:
        counts = self.docs.pop(doc_id, None)
        if counts is None:
            return
        self.lengths.pop(doc_id, None)
        for term in counts:
            self.df[term] -= 1
            if self.df[term] <= 0:
                del self.df[term]

    @property
    def avgdl(self) -> float:
        return (sum(self.lengths.values()) / len(self.lengths)) if self.lengths else 0.0

    def search(self, query: str, candidate_ids: list[str] | None = None) -> list[tuple[str, float]]:
        q = tokenize(query)
        if not q or not self.docs:
            return []
        n = len(self.docs)
        avgdl = self.avgdl or 1.0
        ids = candidate_ids if candidate_ids is not None else list(self.docs)
        results: list[tuple[str, float]] = []
        for doc_id in ids:
            counts = self.docs.get(doc_id)
            if not counts:
                continue
            dl = self.lengths.get(doc_id, 0) or 1
            score = 0.0
            for term in q:
                tf = counts.get(term, 0)
                if not tf:
                    continue
                idf = math.log(1 + (n - self.df.get(term, 0) + 0.5) / (self.df.get(term, 0) + 0.5))
                denom = tf + self.k1 * (1 - self.b + self.b * dl / avgdl)
                score += idf * tf * (self.k1 + 1) / denom
            if score > 0:
                results.append((doc_id, score))
        results.sort(key=lambda x: -x[1])
        return results
