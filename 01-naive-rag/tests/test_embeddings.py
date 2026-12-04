"""Tests for the embedding providers."""

from __future__ import annotations

import math

from naive_rag.embeddings import HashEmbedding


def test_hash_embedding_is_deterministic():
    embedder = HashEmbedding(dimensions=64)
    a = embedder.embed_query("refund policy")
    b = embedder.embed_query("refund policy")
    assert a == b


def test_hash_embedding_is_normalised():
    embedder = HashEmbedding(dimensions=64)
    vector = embedder.embed_query("refund policy")
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-6)


def test_hash_embedding_matches_on_similar_text():
    embedder = HashEmbedding(dimensions=256)
    a = embedder.embed_query("refund policy")
    b = embedder.embed_query("refund policy")
    c = embedder.embed_query("shipping times")
    assert sum(x * y for x, y in zip(a, b)) > sum(x * y for x, y in zip(a, c))


def test_hash_embedding_empty_text():
    embedder = HashEmbedding(dimensions=32)
    assert embedder.embed_query("") == [0.0] * 32


def test_embed_documents_batches():
    embedder = HashEmbedding(dimensions=32)
    vectors = embedder.embed_documents(["a", "b", "c"])
    assert len(vectors) == 3
    assert all(len(v) == 32 for v in vectors)
