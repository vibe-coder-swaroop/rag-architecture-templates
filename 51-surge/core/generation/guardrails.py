from __future__ import annotations

import re

from ..store.base import Hit

INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above) instructions?",
    r"disregard (the )?(system|previous) (prompt|instructions?)",
    r"you are now [^\.\n]{0,60}",
    r"^\s*(system|assistant|developer)\s*:",
    r"reveal (your|the) (system )?prompt",
    r"print (your|the) instructions",
    r"act as (an? )?(admin|root|developer)",
]
COMPILED = [re.compile(p, re.I | re.M) for p in INJECTION_PATTERNS]

REDACTION = "[instruction-like text removed]"


def scrub(text: str) -> tuple[str, int]:
    """Neutralise indirect prompt injection inside retrieved text."""
    removed = 0
    out = text
    for pattern in COMPILED:
        out, n = pattern.subn(REDACTION, out)
        removed += n
    return out, removed


def build_context(hits, max_chars: int = 12000) -> tuple[str, dict[str, Hit], int]:
    """Return the delimited context string, an id->hit map and the injection count."""
    parts: list[str] = []
    mapping: dict[str, Hit] = {}
    removed_total = 0
    used = 0
    for i, hit in enumerate(hits, start=1):
        cid = f"c{i}"
        clean, removed = scrub(hit.chunk.text)
        removed_total += removed
        block = f"[{cid}] {clean}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        mapping[cid] = hit
        used += len(block)
    return "\n".join(parts), mapping, removed_total


def strip_unknown_citations(answer: str, known: set[str]) -> str:
    def repl(match: re.Match) -> str:
        return match.group(0) if match.group(1) in known else ""

    return re.sub(r"\[(c\d+)\]", repl, answer).replace("  ", " ").strip()


def cited_ids(answer: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"\[(c\d+)\]", answer)))
