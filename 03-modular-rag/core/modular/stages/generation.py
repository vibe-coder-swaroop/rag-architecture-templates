"""Generation modules: how the answer is written from the evidence."""

from __future__ import annotations

import re

from ..base import ModuleContext, ModuleDeps, Stage
from ..registry import register

# A direct-route question never reaches the corpus, so it gets a plain reply
# instead of a refusal.
DIRECT_REPLY = "Ask me about the documents and I will answer from them."

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_MARKER_RE = re.compile(r"\[(c\d+)\]")


def sentences(text: str) -> list[str]:
    """Split text into sentences."""
    return [part.strip() for part in _SENTENCE_RE.split(text.strip()) if part.strip()]


def citation_dicts(answer) -> list[dict]:
    """Shape the citations the way the API returns them."""
    return [
        {
            "marker": citation.marker,
            "file": citation.file,
            "page": citation.page,
            "chunk_id": citation.chunk_id,
            "table_label": citation.table_label,
        }
        for citation in answer.citations
    ]


def _write_answer(ctx: ModuleContext, deps: ModuleDeps) -> None:
    """Produce the standard grounded answer into the context."""
    if ctx.route == "direct":
        ctx.text = DIRECT_REPLY
        ctx.refused = False
        ctx.notes.append("generation: direct reply, no evidence used")
        return
    answer = deps.generator.generate(ctx.query, ctx.retrieval)
    ctx.answer = answer
    ctx.text = answer.text
    ctx.refused = answer.refused
    ctx.citations = citation_dicts(answer)


@register("generation", "cited", "Answer with a citation marker on every factual sentence.")
class CitedGenerator(Stage):
    """The standard answer: full text, every claim carries a marker."""

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        _write_answer(ctx, deps)
        return ctx


@register("generation", "concise", "Keep only the first cited sentence.")
class ConciseGenerator(Stage):
    """One sentence, with the citation markers of the full answer kept.

    Cheaper to read and to pass on to a downstream system, at the cost of
    dropping every claim after the first.
    """

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        _write_answer(ctx, deps)
        if ctx.refused or ctx.answer is None:
            return ctx
        parts = sentences(ctx.text)
        if parts:
            ctx.text = parts[0]
        if not _MARKER_RE.findall(ctx.text):
            markers = _MARKER_RE.findall(ctx.answer.text)
            if markers:
                ctx.text = f"{ctx.text} [{markers[0]}]"
        return ctx


@register("generation", "structured", "Return the answer as a bullet list of cited statements.")
class StructuredGenerator(Stage):
    """One bullet per claim, which reads well in a client UI."""

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        _write_answer(ctx, deps)
        if ctx.refused or ctx.answer is None:
            return ctx
        ctx.text = "\n".join(f"- {part}" for part in sentences(ctx.text))
        return ctx
