"""Retrieval modules: the part of the pipeline that finds evidence."""

from __future__ import annotations

from ...retrieval.pipeline import RetrievalResult
from ..base import ModuleContext, ModuleDeps, Stage
from ..registry import register


@register("retrieval", "dense", "Dense vector search only.")
class DenseRetriever(Stage):
    """Retrieve by embedding similarity alone.

    Cheapest of the three: one embedding and one vector search.
    """

    defaults = {"mode": "dense", "rerank": False}

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        if ctx.route == "direct":
            ctx.retrieval = RetrievalResult(refused=True)
            ctx.notes.append("retrieval: skipped, direct route")
            return ctx
        overrides = {**self.defaults, **self.params}
        ctx.retrieval = deps.retrieval.retrieve(ctx.query, ctx.filters, overrides)
        return ctx


@register("retrieval", "hybrid", "BM25 and dense search fused with reciprocal rank fusion.")
class HybridRetriever(Stage):
    """Retrieve with both a lexical and a dense index.

    The two candidate lists are merged with reciprocal rank fusion, so a
    passage that ranks well on either side survives.
    """

    defaults = {"mode": "hybrid", "rerank": False}

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        if ctx.route == "direct":
            ctx.retrieval = RetrievalResult(refused=True)
            ctx.notes.append("retrieval: skipped, direct route")
            return ctx
        overrides = {**self.defaults, **self.params}
        ctx.retrieval = deps.retrieval.retrieve(ctx.query, ctx.filters, overrides)
        return ctx


@register("retrieval", "hybrid_rerank", "Hybrid retrieval plus a cross-encoder rerank pass.")
class HybridRerankRetriever(Stage):
    """Retrieve with both indexes, then rescore the candidates.

    The reranker reads the question and every candidate passage together, so
    it can reorder passages that neither index ranked highly. It costs one
    extra model call per candidate.
    """

    defaults = {"mode": "hybrid", "rerank": True}

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        if ctx.route == "direct":
            ctx.retrieval = RetrievalResult(refused=True)
            ctx.notes.append("retrieval: skipped, direct route")
            return ctx
        overrides = {**self.defaults, **self.params}
        ctx.retrieval = deps.retrieval.retrieve(ctx.query, ctx.filters, overrides)
        return ctx
