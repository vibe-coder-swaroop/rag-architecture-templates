"""Reasoning modules: what to do with the evidence that was retrieved."""

from __future__ import annotations

import re
from typing import Any

from ...text import RELEVANCE_THRESHOLD, best_overlap, tokenize
from ..base import ModuleContext, ModuleDeps, Stage
from ..registry import register

_SPLIT_RE = re.compile(r"\s+(?:and|then|also)\s+|[;,]|\?")


def split_question(question: str, max_parts: int = 3) -> list[str]:
    """Break a compound question into its parts."""
    parts = [part.strip(" .") for part in _SPLIT_RE.split(question) if part and part.strip(" .")]
    return parts[:max_parts] or [question]


@register("reasoning", "direct", "Use the retrieved evidence exactly as it came back.")
class DirectReasoner(Stage):
    """No reasoning at all: the retrieval result is the context."""

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        return ctx


@register("reasoning", "decompose", "Split the question and retrieve for every part.")
class DecomposeReasoner(Stage):
    """Retrieve once per part of a compound question.

    The hits from the original retrieval are kept first, so the parts add
    evidence rather than replacing it.
    """

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.max_parts = int(self.params.get("max_parts", 3))
        self.k_final = int(self.params.get("k_final", 3))

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        parts = split_question(ctx.query, self.max_parts)
        if len(parts) <= 1:
            ctx.notes.append("reasoning: nothing to decompose")
            return ctx
        seen = {hit.chunk.chunk_id for hit in ctx.retrieval.hits}
        for part in parts:
            extra = deps.retrieval.retrieve(part, ctx.filters, {"k_final": self.k_final})
            for hit in extra.hits:
                if hit.chunk.chunk_id not in seen:
                    seen.add(hit.chunk.chunk_id)
                    ctx.retrieval.hits.append(hit)
        ctx.retrieval.stages["decompose"] = len(parts)
        ctx.notes.append(f"reasoning: decomposed into {len(parts)} parts")
        return ctx


@register("reasoning", "filter", "Drop evidence that does not mention the question.")
class FilterReasoner(Stage):
    """Prune the context down to the passages that talk about the question.

    Scoring uses the same per-sentence overlap and the same threshold as the
    offline grader, so the filter and the grader cannot disagree about what
    counts as relevant.
    """

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.threshold = float(self.params.get("threshold", RELEVANCE_THRESHOLD))

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        query_tokens = set(tokenize(ctx.query))
        if not query_tokens:
            return ctx
        kept = [
            hit
            for hit in ctx.retrieval.hits
            if best_overlap(query_tokens, hit.chunk.text) >= self.threshold
        ]
        dropped = len(ctx.retrieval.hits) - len(kept)
        ctx.retrieval.hits = kept
        if kept:
            ctx.retrieval.top_score = kept[0].score
        else:
            ctx.retrieval.refused = True
        ctx.notes.append(f"reasoning: kept {len(kept)}, dropped {dropped}")
        return ctx
