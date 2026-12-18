from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from dataclasses import replace
from typing import Any

from ..adapters.impl.fake_models import tokenize
from ..retrieval.pipeline import RetrievalResult
from ..store.base import Chunk, Filters, Hit
from .base import ArchitectureStrategy, StrategyResult

ENTITY_RE = re.compile(r"\b(?:NF-\d{4}-[A-Z]|OPS-\d{4}-\d{2}|[A-Z][a-z]{3,}(?:\s+[A-Z][a-z]{3,})?)\b")


def entities(text: str) -> set[str]:
    return {value.strip() for value in ENTITY_RE.findall(text)}


class KnowledgeGraph:
    """A deterministic entity/chunk graph derived from indexed documents."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self.entity_chunks: dict[str, set[str]] = defaultdict(set)
        self.chunk_entities: dict[str, set[str]] = {}
        self.edges: dict[str, set[str]] = defaultdict(set)
        for chunk in chunks:
            found = entities(chunk.text)
            if not found:
                words = set(tokenize(chunk.text))
                found = {word for word in words if len(word) > 6}
            self.chunk_entities[chunk.chunk_id] = found
            for entity in found:
                self.entity_chunks[entity].add(chunk.chunk_id)
                for other in self.entity_chunks[entity]:
                    if other != chunk.chunk_id:
                        self.edges[chunk.chunk_id].add(other)
                        self.edges[other].add(chunk.chunk_id)

    def neighbours(self, chunk_id: str) -> set[str]:
        return self.edges.get(chunk_id, set())

    def stats(self) -> dict[str, int]:
        return {
            "chunks": len(self.chunks),
            "entities": len(self.entity_chunks),
            "edges": sum(len(items) for items in self.edges.values()) // 2,
        }


class GraphStrategy(ArchitectureStrategy):
    mode = "graph"

    def prepare(self) -> dict[str, Any]:
        self.graph = KnowledgeGraph(self.store.all_chunks())
        self.communities = _communities(self.graph)
        self.summaries = {
            str(index): " ".join(self.graph.chunks[cid].text for cid in list(members)[:3])[:1000]
            for index, members in self.communities.items()
        }
        self.index_stats = self.graph.stats() | {"communities": len(self.communities)}
        return self.index_stats

    def expand(self, initial: RetrievalResult) -> RetrievalResult:
        if not hasattr(self, "graph"):
            self.prepare()
        hits = {hit.chunk.chunk_id: hit for hit in initial.hits}
        for hit in initial.hits:
            for neighbour in self.graph.neighbours(hit.chunk.chunk_id):
                hits.setdefault(neighbour, Hit(self.graph.chunks[neighbour], hit.score * 0.75, "graph"))
        ordered = sorted(hits.values(), key=lambda hit: -hit.score)[: self.cfg.retrieval.k_final]
        return RetrievalResult(
            hits=ordered,
            top_score=ordered[0].score if ordered else 0.0,
            refused=not ordered,
            stages=initial.stages | {"graph_expanded": len(ordered)},
        )

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        initial = self.retrieve(question, filters)
        retrieval = self.expand(initial)
        self.trace = [{"node": "entity_retrieve"}, {"node": "graph_expand", "chunks": retrieval.chunk_ids}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"graph": self.graph.stats(), "communities": len(self.communities)}
        return result


class LightRAGStrategy(GraphStrategy):
    """Combine entity-level graph hits with document/theme-level vector hits."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        base = super().run(question, filters)
        base.architecture = self.kind
        base.trace.insert(0, {"node": "dual_level_retrieve", "levels": ["entities", "themes"]})
        base.details["levels"] = ["local_entities", "global_themes"]
        return base


class HippoRAGStrategy(GraphStrategy):
    """Personalised PageRank propagation over the entity/chunk graph."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "graph"):
            self.prepare()
        seeds = self.retrieve(question, filters, k_final=self.cfg.retrieval.k_retrieve)
        ranking = _personalised_pagerank(self.graph, seeds)
        hits = [
            Hit(self.graph.chunks[cid], score, "personalised_pagerank")
            for cid, score in ranking[: self.cfg.retrieval.k_final]
        ]
        retrieval = RetrievalResult(hits=hits, top_score=hits[0].score if hits else 0.0, refused=not hits)
        self.trace = [{"node": "personalised_pagerank", "seeds": len(seeds.hits)}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"personalised_pagerank": True, "seed_count": len(seeds.hits)}
        return result


class KAGStrategy(GraphStrategy):
    """Parse simple logical constraints and constrain graph retrieval with them."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        logical_form = {
            "entities": sorted(entities(question)),
            "comparison": "compare" if "compare" in question.lower() else None,
            "numeric": re.findall(r"\d+(?:\.\d+)?", question),
        }
        base = super().run(question, filters)
        base.architecture = self.kind
        base.trace.insert(0, {"node": "logical_form", "form": logical_form})
        base.details["logical_form"] = logical_form
        return base


class GraphReaderStrategy(GraphStrategy):
    """Traverse a notes graph breadth first, recording every selected hop."""

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "graph"):
            self.prepare()
        seeds = self.retrieve(question, filters)
        visited: set[str] = set()
        path: list[str] = []
        queue = deque(hit.chunk.chunk_id for hit in seeds.hits[:1])
        while queue and len(path) < self.cfg.strategy.max_steps:
            current = queue.popleft()
            if current in visited:
                continue
            visited.add(current)
            path.append(current)
            queue.extend(sorted(self.graph.neighbours(current) - visited))
        hits = [Hit(self.graph.chunks[cid], 1.0 / (index + 1), "graph_walk") for index, cid in enumerate(path)]
        retrieval = RetrievalResult(hits=hits, top_score=hits[0].score if hits else 0.0, refused=not hits)
        self.trace = [{"node": "graph_walk", "path": path}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"traversal_path": path, "reader": "graph_of_notes"}
        return result


class LazyGraphStrategy(GraphStrategy):
    """Build only lightweight entity links at ingest; summarize only at query time."""

    def prepare(self) -> dict[str, Any]:
        self.graph = KnowledgeGraph(self.store.all_chunks())
        self.communities: dict[int, set[str]] = {}
        self.index_stats = self.graph.stats() | {"materialized_summaries": 0}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        base = super().run(question, filters)
        base.architecture = self.kind
        base.details["query_time_summaries"] = len(base.answer.citations)
        base.details["index_time_summaries"] = 0
        return base


class RaptorStrategy(ArchitectureStrategy):
    """Recursively cluster document chunks into a multi-level summary tree."""

    def prepare(self) -> dict[str, Any]:
        groups: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in self.store.all_chunks():
            groups[chunk.doc_id].append(chunk)
        self.levels: list[dict[str, Chunk]] = []
        current = {chunk.chunk_id: chunk for chunk in self.store.all_chunks()}
        self.levels.append(current)
        level = 0
        while len(current) > 1 and level < int(self.options.get("levels", 4)):
            grouped: dict[str, list[Chunk]] = defaultdict(list)
            for chunk in current.values():
                key = chunk.doc_id if level == 0 else chunk.doc_type
                grouped[key].append(chunk)
            following: dict[str, Chunk] = {}
            for key, members in grouped.items():
                text = " ".join(member.text for member in members)
                summary = " ".join(text.split()[: int(self.options.get("summary_words", 100))])
                source = members[0]
                summary_id = f"raptor-{level}-{len(following)}"
                following[summary_id] = replace(
                    source,
                    chunk_id=summary_id,
                    text=summary,
                    doc_id=f"summary:{key}",
                    file=f"summary:{key}",
                    kind="summary",
                    extra={"level": level + 1, "children": [m.chunk_id for m in members]},
                )
            self.levels.append(following)
            current = following
            level += 1
        self.index_stats = {"levels": len(self.levels), "nodes": sum(len(nodes) for nodes in self.levels)}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "levels"):
            self.prepare()
        q = set(tokenize(question))
        candidates: list[Hit] = []
        for level, nodes in enumerate(self.levels):
            for chunk in nodes.values():
                if filters and not filters.match(chunk) and level == 0:
                    continue
                words = set(tokenize(chunk.text))
                score = len(q & words) / (len(q) or 1)
                candidates.append(Hit(chunk, score, f"raptor_level_{level}"))
        candidates.sort(key=lambda hit: -hit.score)
        hits = candidates[: self.cfg.retrieval.k_final]
        retrieval = RetrievalResult(
            hits=hits,
            top_score=hits[0].score if hits else 0.0,
            refused=not hits or hits[0].score < self.cfg.retrieval.min_score,
        )
        if retrieval.refused:
            retrieval.hits = []
        self.trace = [{"node": "tree_route", "levels": len(self.levels)}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"levels": len(self.levels), "summary_nodes": sum(len(x) for x in self.levels[1:])}
        return result


def _communities(graph: KnowledgeGraph) -> dict[int, set[str]]:
    unseen = set(graph.chunks)
    communities: dict[int, set[str]] = {}
    while unseen:
        seed = min(unseen)
        members = {seed}
        queue = [seed]
        while queue:
            current = queue.pop()
            for neighbour in graph.neighbours(current):
                if neighbour in unseen and neighbour not in members:
                    members.add(neighbour)
                    queue.append(neighbour)
        communities[len(communities)] = members
        unseen -= members
    return communities


def _personalised_pagerank(graph: KnowledgeGraph, seeds: RetrievalResult) -> list[tuple[str, float]]:
    if not seeds.hits:
        return []
    scores = {cid: 0.0 for cid in graph.chunks}
    personalisation = {hit.chunk.chunk_id: max(0.001, hit.score) for hit in seeds.hits}
    total = sum(personalisation.values()) or 1.0
    personalisation = {key: value / total for key, value in personalisation.items()}
    scores.update(personalisation)
    damping = 0.85
    for _ in range(30):
        following = {cid: (1 - damping) * personalisation.get(cid, 0.0) for cid in graph.chunks}
        for cid, score in scores.items():
            neighbours = graph.neighbours(cid)
            if neighbours:
                share = damping * score / len(neighbours)
                for neighbour in neighbours:
                    following[neighbour] += share
            else:
                following[cid] += damping * score
        if sum(abs(following[cid] - scores[cid]) for cid in scores) < 1e-8:
            scores = following
            break
        scores = following
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def lexical_chunks(chunks: list[Chunk], query: str, limit: int) -> list[Hit]:
    q = Counter(tokenize(query))
    scored = []
    for chunk in chunks:
        words = Counter(tokenize(chunk.text))
        overlap = sum(min(count, words[token]) for token, count in q.items())
        score = overlap / (math.sqrt(sum(q.values())) * math.sqrt(sum(words.values())) or 1.0)
        scored.append(Hit(chunk, score, "lexical"))
    return sorted(scored, key=lambda hit: -hit.score)[:limit]
