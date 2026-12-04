"""Tests for the vector store backends."""

from __future__ import annotations

from naive_rag.embeddings import HashEmbedding
from naive_rag.schemas import Chunk
from naive_rag.vectorstore import MemoryVectorStore


def _chunks():
    return [
        Chunk(id="a", text="Refunds are available within 30 days.", source="policy.txt", chunk_index=0),
        Chunk(id="b", text="Shipping is free over 50 dollars.", source="policy.txt", chunk_index=1),
        Chunk(id="c", text="Support is open 9am to 6pm Eastern.", source="policy.txt", chunk_index=2),
    ]


def test_add_and_count():
    store = MemoryVectorStore()
    embedder = HashEmbedding(dimensions=128)
    chunks = _chunks()
    vectors = embedder.embed_documents([c.text for c in chunks])
    assert store.add(chunks, vectors) == 3
    assert store.count() == 3


def test_search_ranks_by_similarity():
    store = MemoryVectorStore()
    embedder = HashEmbedding(dimensions=256)
    chunks = _chunks()
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.add(chunks, vectors)

    hits = store.search(embedder.embed_query("refund window"), top_k=1)
    assert len(hits) == 1
    assert hits[0].chunk.id == "a"
    assert hits[0].score > 0


def test_search_respects_top_k():
    store = MemoryVectorStore()
    embedder = HashEmbedding(dimensions=128)
    chunks = _chunks()
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.add(chunks, vectors)

    assert len(store.search(embedder.embed_query("policy"), top_k=2)) == 2


def test_min_score_filters_weak_hits():
    store = MemoryVectorStore()
    embedder = HashEmbedding(dimensions=128)
    chunks = _chunks()
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.add(chunks, vectors)

    assert store.search(embedder.embed_query("xyzzy"), top_k=3, min_score=0.99) == []


def test_reset_clears_store():
    store = MemoryVectorStore()
    embedder = HashEmbedding(dimensions=64)
    chunks = _chunks()
    store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    store.reset()
    assert store.count() == 0
    assert store.search(embedder.embed_query("refund"), top_k=3) == []
