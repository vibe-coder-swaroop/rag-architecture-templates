from __future__ import annotations

import hashlib
import re

PATTERNS = {
    "EMAIL": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "PHONE": re.compile(r"\b(?:\+44\s?7\d{3}|07\d{3})\s?\d{3}\s?\d{3}\b"),
    "NI": re.compile(r"\b[A-CEGHJ-PR-TW-Z]{2}\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b", re.I),
    "BANK": re.compile(r"\b\d{2}-\d{2}-\d{2}\s+\d{8}\b"),
}


def redact_pii(text: str) -> tuple[str, dict[str, str]]:
    mapping: dict[str, str] = {}
    out = text
    for label, pattern in PATTERNS.items():
        def replace(match: re.Match, label: str = label) -> str:
            raw = match.group(0)
            token = f"<{label}_{hashlib.sha1(raw.encode()).hexdigest()[:8]}>"
            mapping[token] = raw
            return token

        out = pattern.sub(replace, out)
    return out, mapping
