"""Embedding providers.

Three interchangeable implementations behind one Protocol:

* OpenAIEmbedding  - OpenAI or any OpenAI-compatible endpoint (incl. vLLM).
* OllamaEmbedding  - local models such as nomic-embed-text / bge-m3.
* HashEmbedding    - deterministic, offline, no API key. Used by the test
  suite and the zero-config demo.

Critical rule: documents and queries MUST be embedded with the same model.
Mixing models silently destroys retrieval quality.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol, Sequence, runtime_checkable


@runtime_checkable
class Embedder(Protocol):
    """Minimal contract every embedding provider satisfies."""

    model: str
    dimensions: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of documents."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query."""
        ...


def _normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0:
        return vector
    return [v / norm for v in vector]


def _tokenise(text: str) -> list[str]:
    """Lowercase, split on non-alphanumerics, and lightly stem each token."""
    out: list[str] = []
    token: list[str] = []
    for char in text.lower():
        if char.isalnum():
            token.append(char)
        elif token:
            out.append(_stem("".join(token)))
            token = []
    if token:
        out.append(_stem("".join(token)))
    return out


def _stem(word: str) -> str:
    """Crude suffix stripping so "refunds" and "refund" collide.

    Not a real stemmer - just enough for lexical matching to work offline.
    """
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 4 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


class HashEmbedding:
    """Deterministic hashing embedder. No network, no API key, no cost.

    Each token is hashed into a fixed number of buckets. This is *not* a
    semantic model - it only matches on lexical overlap - but it makes the
    whole pipeline runnable and testable offline.
    """

    def __init__(self, dimensions: int = 512, model: str = "hash-offline") -> None:
        if dimensions < 8:
            raise ValueError("dimensions must be >= 8")
        self.dimensions = dimensions
        self.model = model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = _tokenise(text)
        if not tokens:
            return vector
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return _normalise(vector)


class OpenAIEmbedding:
    """Embeddings from an OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str = "",
        base_url: str = "https://api.openai.com/v1",
        dimensions: int = 1536,
        timeout: float = 60.0,
        batch_size: int = 64,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.dimensions = dimensions
        self.timeout = timeout
        self.batch_size = max(1, batch_size)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vectors.extend(self._request(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._request([text])[0]

    def _request(self, inputs: list[str]) -> list[list[float]]:
        import httpx

        payload: dict[str, object] = {"model": self.model, "input": inputs}
        # Only send dimensions when the endpoint/model understands it.
        if "text-embedding-3" in self.model:
            payload["dimensions"] = self.dimensions

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/embeddings", json=payload, headers=headers
            )
            response.raise_for_status()
            body = response.json()

        data = sorted(body["data"], key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in data]


class OllamaEmbedding:
    """Embeddings from a local Ollama server."""

    def __init__(
        self,
        model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dimensions: int = 768,
        timeout: float = 120.0,
        batch_size: int = 32,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dimensions = dimensions
        self.timeout = timeout
        self.batch_size = max(1, batch_size)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vectors.extend(self._request(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._request([text])[0]

    def _request(self, inputs: list[str]) -> list[list[float]]:
        import httpx

        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": inputs},
            )
            response.raise_for_status()
            body = response.json()
        return body["embeddings"]
