"""Routing modules: decide how a question should be handled."""

from __future__ import annotations

from ...generation.prompts import ROUTE_SYSTEM
from ..base import ModuleContext, ModuleDeps, Stage
from ..registry import register

# The chat model is asked to classify into these labels; they are mapped onto
# the pipeline's own route names.
_MODEL_ROUTES = {
    "no_retrieval": "direct",
    "single_source": "retrieve",
    "multi_source": "decompose",
    "sql": "retrieve",
}


@register("routing", "always", "Always retrieve, with no routing decision.")
class AlwaysRouter(Stage):
    """Baseline router: every question goes straight to retrieval."""

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        ctx.route = "retrieve"
        ctx.notes.append("routing: retrieve (always)")
        return ctx


@register("routing", "keyword", "Deterministic keyword rules, with no model call.")
class KeywordRouter(Stage):
    """Route on the shape of the question alone.

    Greetings are answered without touching the corpus, compound questions
    are broken up, and everything else is a single retrieval.
    """

    GREETINGS = {"hi", "hello", "hey", "thanks", "thank you"}

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        text = ctx.query.strip().lower()
        if text in self.GREETINGS:
            ctx.route = "direct"
        elif " and " in text or text.count("?") > 1:
            ctx.route = "decompose"
        else:
            ctx.route = "retrieve"
        ctx.notes.append(f"routing: {ctx.route}")
        return ctx


@register("routing", "llm", "Ask the chat model to classify the question.")
class ModelRouter(Stage):
    """Route with the chat model instead of rules.

    One extra model call per question, in exchange for a decision that
    understands the wording rather than the punctuation.
    """

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        result = deps.llm.complete(
            ROUTE_SYSTEM,
            [{"role": "user", "content": ctx.query}],
        )
        label = result.text.strip().lower()
        ctx.route = _MODEL_ROUTES.get(label, "retrieve")
        ctx.notes.append(f"routing: {label} -> {ctx.route}")
        return ctx
