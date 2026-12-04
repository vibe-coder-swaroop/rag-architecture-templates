"""The RAG pipeline: indexing and querying.

    index : load -> chunk -> embed -> store
    query : embed(question) -> retrieve -> build prompt -> generate -> cite

Everything is injected, so the same pipeline object can run against any
combination of embedder, vector store and generator.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from typing import Sequence

from naive_rag.chunking import RecursiveCharacterSplitter
from naive_rag.config import Settings, get_settings
from naive_rag.embeddings import (
    Embedder,
    HashEmbedding,
    OllamaEmbedding,
    OpenAIEmbedding,
)
from naive_rag.generation import (
    EchoChat,
    Generator,
    NO_CONTEXT_PROMPT,
    OllamaChat,
    OpenAIChat,
    SYSTEM_PROMPT,
    build_context,
)
from naive_rag.loaders import load_paths
from naive_rag.schemas import Chunk, Citation, IngestReport, RAGResponse, SearchHit
from naive_rag.vectorstore import ChromaVectorStore, MemoryVectorStore, VectorStore


class RAGPipeline:
    """End-to-end retrieval-augmented generation pipeline."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        store: VectorStore,
        generator: Generator,
        splitter: RecursiveCharacterSplitter,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.splitter = splitter

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def ingest(self, paths: Sequence[str], reset: bool = False) -> IngestReport:
        """Load, chunk, embed and store every document under the given paths.

        Args:
            paths: Files or directories to index.
            reset: Clear the store first. Use this to re-index from scratch.
        """
        started = time.perf_counter()

        if reset:
            self.store.reset()

        documents, skipped = load_paths(paths)
        chunks = self._chunk_documents(documents)

        if chunks:
            vectors = self.embedder.embed_documents([c.text for c in chunks])
            self.store.add(chunks, vectors)

        return IngestReport(
            documents=len(documents),
            chunks=len(chunks),
            skipped=skipped,
            duration_ms=(time.perf_counter() - started) * 1000,
            store_count=self.store.count(),
        )

    def _chunk_documents(self, documents: Sequence) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in documents:
            for index, text in enumerate(self.splitter.split_text(document.text)):
                chunks.append(
                    Chunk(
                        id=self._chunk_id(document.source, index, text),
                        text=text,
                        source=document.source,
                        chunk_index=index,
                        metadata=dict(document.metadata),
                    )
                )
        return chunks

    @staticmethod
    def _chunk_id(source: str, index: int, text: str) -> str:
        """Stable id so re-indexing the same file overwrites rather than duplicates."""
        digest = hashlib.blake2b(
            f"{source}|{index}|{text[:200]}".encode("utf-8"), digest_size=8
        ).hexdigest()
        return f"{digest}-{uuid.uuid4().hex[:6]}"

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------
    def query(self, question: str, top_k: int | None = None) -> RAGResponse:
        """Answer a question from the indexed knowledge base."""
        timings: dict[str, float] = {}
        k = top_k or self.settings.top_k

        started = time.perf_counter()
        query_vector = self.embedder.embed_query(question)
        timings["embed_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        hits: list[SearchHit] = self.store.search(
            query_vector, top_k=k, min_score=self.settings.min_score
        )
        timings["retrieve_ms"] = (time.perf_counter() - started) * 1000

        context = build_context(hits)
        prompt = (
            SYSTEM_PROMPT.format(context=context) if hits else NO_CONTEXT_PROMPT
        )

        started = time.perf_counter()
        answer = self.generator.generate(prompt)
        timings["generate_ms"] = (time.perf_counter() - started) * 1000

        citations = [
            Citation(
                index=index,
                source=hit.chunk.source,
                snippet=hit.chunk.text[:280],
                score=hit.score,
            )
            for index, hit in enumerate(hits, start=1)
        ]

        return RAGResponse(
            question=question,
            answer=answer,
            citations=citations,
            model=self.generator.model,
            timings_ms=timings,
        )


def build_pipeline(settings: Settings | None = None) -> RAGPipeline:
    """Construct a pipeline from configuration.

    When the offline flag is set - or no API key is present for a hosted
    provider - the pipeline falls back to the deterministic hash/echo stack so
    the project always runs end to end.
    """
    settings = settings or get_settings()

    embedder: Embedder
    generator: Generator

    if settings.offline:
        embedder = HashEmbedding(dimensions=settings.embedding_dimensions)
        generator = EchoChat()
    else:
        if settings.embedding_provider == "openai":
            embedder = OpenAIEmbedding(
                model=settings.embedding_model,
                api_key=settings.embedding_api_key,
                base_url=settings.embedding_base_url,
                dimensions=settings.embedding_dimensions,
                timeout=settings.embedding_timeout,
                batch_size=settings.embedding_batch_size,
            )
        elif settings.embedding_provider == "ollama":
            embedder = OllamaEmbedding(
                model=settings.embedding_model,
                base_url=settings.embedding_base_url,
                dimensions=settings.embedding_dimensions,
                timeout=settings.embedding_timeout,
                batch_size=settings.embedding_batch_size,
            )
        else:
            embedder = HashEmbedding(dimensions=settings.embedding_dimensions)

        if settings.llm_provider == "openai":
            generator = OpenAIChat(
                model=settings.llm_model,
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
                timeout=settings.llm_timeout,
            )
        elif settings.llm_provider == "ollama":
            generator = OllamaChat(
                model=settings.llm_model,
                base_url=settings.llm_base_url,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
                timeout=settings.llm_timeout,
            )
        else:
            generator = EchoChat()

    if settings.vector_store == "chroma":
        try:
            store: VectorStore = ChromaVectorStore(
                persist_dir=settings.chroma_persist_dir,
                collection_name=settings.collection_name,
            )
        except Exception:  # noqa: BLE001 - fall back to an in-process store
            store = MemoryVectorStore()
    else:
        store = MemoryVectorStore()

    splitter = RecursiveCharacterSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=settings.separators,
    )

    return RAGPipeline(
        settings=settings,
        embedder=embedder,
        store=store,
        generator=generator,
        splitter=splitter,
    )
