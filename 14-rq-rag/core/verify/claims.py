from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..adapters.base import ChatLLM, Entailment
from ..generation.generate import Answer
from ..generation.prompts import CLAIMS_SYSTEM


@dataclass
class VerifiedClaim:
    claim: str
    source_document: str
    page: int
    quoted_span: str
    verified: bool
    score: float


class Verifier:
    def __init__(self, llm: ChatLLM, nli: Entailment, threshold: float = 0.5) -> None:
        self.llm = llm
        self.nli = nli
        self.threshold = threshold

    def verify(self, answer: Answer, unsupported_action: str = "flag") -> tuple[str, list[VerifiedClaim], bool]:
        raw = self.llm.complete(
            CLAIMS_SYSTEM,
            [{"role": "user", "content": answer.text}],
            max_tokens=400,
        ).text
        try:
            claims = json.loads(raw)
        except json.JSONDecodeError:
            claims = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[c\d+\]", "", answer.text))
                if s.strip()
            ]

        evidence = list(answer.context_map.values())
        verified: list[VerifiedClaim] = []
        kept: list[str] = []

        for claim in claims:
            best = None
            best_score = 0.0
            for hit in evidence:
                score = self.nli.entails(hit.chunk.text, claim)
                if score > best_score:
                    best_score, best = score, hit
            ok = best is not None and best_score >= self.threshold
            if best is not None:
                verified.append(
                    VerifiedClaim(
                        claim=claim,
                        source_document=best.chunk.file,
                        page=best.chunk.page,
                        quoted_span=best.chunk.text[:500],
                        verified=ok,
                        score=best_score,
                    )
                )
            if ok or unsupported_action == "flag":
                kept.append(claim if ok else f"{claim} [UNVERIFIED]")

        needs_review = any(not c.verified for c in verified) or not verified
        return " ".join(kept), verified, needs_review
