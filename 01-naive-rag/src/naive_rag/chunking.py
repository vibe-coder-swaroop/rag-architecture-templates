"""Recursive character text splitting.

Deliberately boring: 2026 benchmarks show fixed-size recursive splitting with
10-20% overlap beating "smart" semantic chunking on real corpora. Start here
and only change it when your own evaluation says to.

The splitter tries the coarsest separator first and only falls back to finer
ones for text that is still too large, so sentences and paragraphs stay intact
wherever possible.
"""

from __future__ import annotations

from typing import Sequence

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


class RecursiveCharacterSplitter:
    """Split text into overlapping chunks on a character budget.

    Args:
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Characters of overlap carried between adjacent chunks.
        separators: Ordered separators, coarsest first. The final empty string
            means "split into individual characters" as a last resort.
    """

    def __init__(
        self,
        chunk_size: int = 2000,
        chunk_overlap: int = 300,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must not be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = tuple(separators)

    def split_text(self, text: str) -> list[str]:
        """Split a single string into chunks."""
        if not text or not text.strip():
            return []
        return self._split(text.strip(), list(self.separators))

    def split_documents(self, texts: Sequence[str]) -> list[str]:
        """Split a sequence of strings, preserving order."""
        out: list[str] = []
        for text in texts:
            out.extend(self.split_text(text))
        return out

    # ------------------------------------------------------------------
    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        separator, rest = self._pick_separator(text, separators)
        if separator == "":
            return self._hard_split(text)

        parts = text.split(separator)
        # Re-join pieces that are too small, then recurse into the big ones.
        good: list[str] = []
        chunks: list[str] = []
        for part in parts:
            if len(part) < self.chunk_size:
                good.append(part)
                continue
            if good:
                chunks.extend(self._merge(good, separator))
                good = []
            chunks.extend(self._split(part, rest))
        if good:
            chunks.extend(self._merge(good, separator))
        return [c for c in chunks if c.strip()]

    def _pick_separator(self, text: str, separators: list[str]) -> tuple[str, list[str]]:
        for index, separator in enumerate(separators):
            if separator == "":
                return "", []
            if separator in text:
                return separator, list(separators[index + 1 :])
        return "", []

    def _merge(self, parts: list[str], separator: str) -> list[str]:
        """Greedily pack parts into chunks under the size budget."""
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0
        sep_len = len(separator)

        for part in parts:
            addition = len(part) + (sep_len if current else 0)
            if current and current_len + addition > self.chunk_size:
                chunks.append(separator.join(current).strip())
                # Carry the tail of the previous chunk forward as overlap.
                overlap: list[str] = []
                overlap_len = 0
                for prev in reversed(current):
                    if overlap_len + len(prev) > self.chunk_overlap:
                        break
                    overlap.insert(0, prev)
                    overlap_len += len(prev) + sep_len
                current = overlap
                current_len = overlap_len
                addition = len(part) + (sep_len if current else 0)
            current.append(part)
            current_len += addition

        if current:
            chunks.append(separator.join(current).strip())
        return [c for c in chunks if c]

    def _hard_split(self, text: str) -> list[str]:
        step = max(1, self.chunk_size - self.chunk_overlap)
        return [
            text[i : i + self.chunk_size]
            for i in range(0, len(text), step)
            if text[i : i + self.chunk_size].strip()
        ]
