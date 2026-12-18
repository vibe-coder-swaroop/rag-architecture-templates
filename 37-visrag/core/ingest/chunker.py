from __future__ import annotations

import hashlib
import re

from ..store.base import Chunk
from .loaders import LoadedDoc, Page

WORD_RE = re.compile(r"\S+")


def approx_tokens(text: str) -> int:
    return max(1, int(len(WORD_RE.findall(text)) * 1.3))


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _split_recursive(text: str, size_tokens: int, overlap_tokens: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buffer: list[str] = []
    budget = 0
    for para in paragraphs:
        cost = approx_tokens(para)
        if budget + cost > size_tokens and buffer:
            chunks.append("\n\n".join(buffer))
            if overlap_tokens > 0 and chunks:
                tail = chunks[-1].split()
                keep = " ".join(tail[-int(overlap_tokens / 1.3) :])
                buffer = [keep] if keep else []
                budget = approx_tokens(keep) if keep else 0
            else:
                buffer, budget = [], 0
        buffer.append(para)
        budget += cost
    if buffer:
        chunks.append("\n\n".join(buffer))
    return chunks or [text.strip()]


def _table_chunks(page: Page) -> list[str]:
    if not page.rows:
        return [page.text] if page.text.strip() else []
    header, *rows = page.rows
    label = page.table_label or "Table"
    out = []
    for row in rows:
        pairs = ", ".join(f"{h}: {v}" for h, v in zip(header, row, strict=False))
        out.append(f"{label} | {pairs}")
    return out


def chunk_document(
    doc: LoadedDoc,
    strategy: str = "recursive",
    size_tokens: int = 800,
    overlap_tokens: int = 100,
) -> list[Chunk]:
    from .triage import classify

    chunks: list[Chunk] = []
    counter = 0
    for page in doc.pages:
        route = classify(page)
        if route == "table" or strategy == "by_row":
            texts = _table_chunks(page)
            kind = "table"
        elif strategy == "by_page":
            texts = [page.text] if page.text.strip() else []
            kind = "text"
        elif route == "scan":
            texts = [page.text] if page.text.strip() else []
            kind = "scan"
        elif route == "figure_heavy":
            texts = [page.text] if page.text.strip() else []
            kind = "figure"
        else:
            texts = _split_recursive(page.text, size_tokens, overlap_tokens)
            kind = "text"

        for text in texts:
            if not text.strip():
                continue
            counter += 1
            chunk_id = f"{_hash(doc.doc_id)}-{page.number}-{counter}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=text.strip(),
                    doc_id=doc.doc_id,
                    file=doc.path,
                    page=page.number,
                    doc_type=doc.doc_type,
                    date=doc.date,
                    table_label=page.table_label,
                    kind=kind,
                    tenant_id=doc.tenant_id,
                    acl=list(doc.acl),
                    content_hash=_hash(text),
                )
            )
    return chunks
