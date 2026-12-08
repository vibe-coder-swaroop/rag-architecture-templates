"""Post-processing modules: what happens to the finished answer.

This is the stage the literature calls the citation module. Here it also
carries the two checks that belong after generation: claim verification and
the question-coverage guardrail.
"""

from __future__ import annotations

from typing import Any

from ...text import RELEVANCE_THRESHOLD, best_overlap, tokenize
from ..base import ModuleContext, ModuleDeps, Stage
from ..registry import register


@register("postprocess", "citations", "Return the citations with the answer; no extra checks.")
class CitationPostProcessor(Stage):
    """The default: hand the answer on as it is."""

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        return ctx


@register("postprocess", "verify", "Check every claim against the evidence with the NLI model.")
class VerifyPostProcessor(Stage):
    """Claim-level verification.

    Unsupported claims are flagged rather than removed, and the answer is
    marked as needing review.
    """

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        if deps.verifier is None or ctx.refused or ctx.answer is None:
            ctx.notes.append("postprocess: verification unavailable")
            return ctx
        verified, claims, needs_review = deps.verifier.verify(
            ctx.answer, deps.cfg.verify.unsupported_action
        )
        ctx.text = verified
        ctx.claims = [claim.__dict__ for claim in claims]
        ctx.needs_review = needs_review
        ctx.notes.append(f"postprocess: {len(claims)} claims checked")
        return ctx


@register("postprocess", "guardrail", "Refuse the answer when the evidence does not cover the question.")
class CoverageGuardrail(Stage):
    """Question-coverage check.

    The retriever decides which passages to return; this stage checks that
    the passages behind the citations still talk about the question. A
    coverage below the threshold means the answer was built from unrelated
    evidence, so it is replaced with the fallback message.
    """

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.threshold = float(self.params.get("threshold", RELEVANCE_THRESHOLD))

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        if ctx.refused or ctx.route == "direct" or ctx.answer is None:
            return ctx
        evidence = list(ctx.answer.context_map.values())
        if not evidence:
            return ctx
        query_tokens = set(tokenize(ctx.query))
        coverage = max(best_overlap(query_tokens, hit.chunk.text) for hit in evidence)
        ctx.coverage = coverage
        if coverage < self.threshold:
            ctx.text = deps.cfg.generation.fallback_message
            ctx.refused = True
            ctx.citations = []
            ctx.notes.append(f"postprocess: refused, coverage {coverage:.3f}")
        return ctx
