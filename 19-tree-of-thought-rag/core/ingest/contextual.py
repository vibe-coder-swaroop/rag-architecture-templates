from __future__ import annotations

import sqlite3
from pathlib import Path

from ..adapters.base import ChatLLM
from ..store.base import Chunk

SYSTEM = (
    "TASK: SUMMARY\n"
    "Write one short sentence placing the following chunk in the context of its document. "
    "Output the sentence only."
)


class ContextualPrefixer:
    """Adds a 1-2 sentence LLM-written context prefix per chunk, cached by content hash."""

    def __init__(self, llm: ChatLLM, cache_path: str = "data/generated/.cache/contextual.sqlite") -> None:
        self.llm = llm
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(cache_path, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS ctx (h TEXT PRIMARY KEY, prefix TEXT)")
        self.conn.commit()

    def _cached(self, key: str) -> str | None:
        row = self.conn.execute("SELECT prefix FROM ctx WHERE h = ?", (key,)).fetchone()
        return row[0] if row else None

    def _store(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO ctx VALUES (?, ?)", (key, value))
        self.conn.commit()

    def apply(self, chunks: list[Chunk]) -> list[Chunk]:
        for chunk in chunks:
            key = f"{chunk.doc_id}:{chunk.content_hash}"
            prefix = self._cached(key)
            if prefix is None:
                result = self.llm.complete(
                    SYSTEM,
                    [{"role": "user", "content": f"Document: {Path(chunk.file).name}\n\n{chunk.text[:1200]}"}],
                    max_tokens=60,
                )
                prefix = result.text.strip().replace("\n", " ")[:300]
                self._store(key, prefix)
            if prefix and not chunk.text.startswith(prefix):
                chunk.text = f"{prefix}\n{chunk.text}"
        return chunks
