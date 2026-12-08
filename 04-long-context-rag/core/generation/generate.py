from __future__ import annotations

from dataclasses import dataclass, field

from ..adapters.base import ChatLLM
from ..config.schema import AppConfig
from ..retrieval.pipeline import RetrievalResult
from . import guardrails
from .prompts import ANSWER_SYSTEM


@dataclass
class Citation:
    marker: str
    file: str
    page: int
    chunk_id: str
    table_label: str | None = None
    quote: str = ""


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    confidence: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = 0.0
    injections_removed: int = 0
    context_map: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "answer": self.text,
            "refused": self.refused,
            "confidence": round(self.confidence, 4),
            "citations": [
                {
                    "marker": c.marker,
                    "file": c.file,
                    "page": c.page,
                    "chunk_id": c.chunk_id,
                    "table_label": c.table_label,
                }
                for c in self.citations
            ],
        }


class Generator:
    def __init__(self, cfg: AppConfig, llm: ChatLLM) -> None:
        self.cfg = cfg
        self.llm = llm

    def generate(self, question: str, retrieval: RetrievalResult) -> Answer:
        if retrieval.refused or not retrieval.hits:
            return Answer(
                text=self.cfg.generation.fallback_message,
                refused=True,
                confidence=0.0,
            )

        context, mapping, removed = guardrails.build_context(
            retrieval.hits, self.cfg.generation.context_max_chars
        )
        tone = f"Tone: {self.cfg.generation.tone}" if self.cfg.generation.tone else ""
        system = ANSWER_SYSTEM.format(
            fallback=self.cfg.generation.fallback_message,
            tone=tone,
            context=context,
        )
        result = self.llm.complete(
            system,
            [{"role": "user", "content": question}],
            max_tokens=self.cfg.generation.max_tokens,
            temperature=self.cfg.generation.temperature,
        )
        text = result.text.strip()
        if text == "NO_CONTEXT":
            text = self.cfg.generation.fallback_message

        text = guardrails.strip_unknown_citations(text, set(mapping))
        ids = guardrails.cited_ids(text)
        citations: list[Citation] = []
        for cid in ids:
            hit = mapping[cid]
            citations.append(
                Citation(
                    marker=cid,
                    file=hit.chunk.file,
                    page=hit.chunk.page,
                    chunk_id=hit.chunk.chunk_id,
                    table_label=hit.chunk.table_label,
                    quote=hit.chunk.text[:500],
                )
            )

        refused = text == self.cfg.generation.fallback_message
        if not refused and not citations:
            text = self.cfg.generation.fallback_message
            refused = True

        if self.cfg.generation.disclaimer:
            text = f"{text}\n\n{self.cfg.generation.disclaimer}"

        return Answer(
            text=text,
            citations=citations,
            refused=refused,
            confidence=retrieval.top_score,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=result.cost_usd,
            injections_removed=removed,
            context_map=mapping,
        )
