"""Vector store backends.

Two interchangeable implementations behind one Protocol:

* ChromaVectorStore - persistent, on-disk, the default. Handles the bulk of
  real use cases and needs no server process.
* MemoryVectorStore - in-process, dependency-free. Used by the test suite and
  the zero-config demo.

Both use cosine similarity, so scores are comparable across backends.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

from naive_rag.schemas import Chunk, SearchHit


@runtime_checkable
class VectorStore(Protocol):
    """Contract every vector store satisfies."""

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> int:
        """Persist chunks with their vectors. Returns the number stored."""
        ...

    def search(
        self, query: list[float], top_k: int = 4, min_score: float = 0.0
    ) -> list[SearchHit]:
        """Return the top-k nearest chunks, optionally filtered by score."""
        ...

    def count(self) -> int:
        """Number of vectors currently stored."""
        ...

    def reset(self) -> None:
        """Remove every vector from the store."""
        ...


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class MemoryVectorStore:
    """In-process store. Fast, ephemeral, no external dependencies."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> int:
        for chunk, vector in zip(chunks, vectors):
            self._chunks[chunk.id] = chunk
            self._vectors[chunk.id] = list(vector)
        return len(chunks)

    def search(
        self, query: list[float], top_k: int = 4, min_score: float = 0.0
    ) -> list[SearchHit]:
        scored = [
            SearchHit(chunk=self._chunks[chunk_id], score=_cosine(query, vector))
            for chunk_id, vector in self._vectors.items()
        ]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        results = [hit for hit in scored[:top_k] if hit.score >= min_score]
        return results

    def count(self) -> int:
        return len(self._vectors)

    def reset(self) -> None:
        self._chunks.clear()
        self._vectors.clear()


class ChromaVectorStore:
    """Persistent ChromaDB store, backed by a local directory."""

    def __init__(
        self,
        persist_dir: str = "./data/chroma",
        collection_name: str = "naive-rag",
    ) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.persist_dir = str(Path(persist_dir).expanduser())
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> int:
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[chunk.id for chunk in chunks],
            embeddings=[list(v) for v in vectors],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                    "metadata": json.dumps(chunk.metadata, default=str),
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def search(
        self, query: list[float], top_k: int = 4, min_score: float = 0.0
    ) -> list[SearchHit]:
        total = self._collection.count()
        if total == 0:
            return []

        result = self._collection.query(
            query_embeddings=[list(query)],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        hits: list[SearchHit] = []
        for index, chunk_id in enumerate(ids):
            distance = float(distances[index]) if index < len(distances) else 0.0
            # Chroma cosine distance is 1 - cosine_similarity.
            score = 1.0 - distance
            if score < min_score:
                continue
            metadata = {}
            if index < len(metadatas) and metadatas[index]:
                raw = metadatas[index].get("metadata")
                if raw:
                    try:
                        metadata = json.loads(raw)
                    except (TypeError, ValueError):
                        metadata = {}
            hits.append(
                SearchHit(
                    chunk=Chunk(
                        id=chunk_id,
                        text=documents[index] if index < len(documents) else "",
                        source=(
                            metadatas[index].get("source", "")
                            if index < len(metadatas) and metadatas[index]
                            else ""
                        ),
                        chunk_index=(
                            int(metadatas[index].get("chunk_index", 0))
                            if index < len(metadatas) and metadatas[index]
                            else 0
                        ),
                        metadata=metadata,
                    ),
                    score=score,
                )
            )
        return hits

    def count(self) -> int:
        return int(self._collection.count())

    def reset(self) -> None:
        self._client.delete_collection(self._collection.name)
        self._collection = self._client.get_or_create_collection(
            name=self._collection.name,
            metadata={"hnsw:space": "cosine"},
        )
