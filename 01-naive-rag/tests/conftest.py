"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from naive_rag.chunking import RecursiveCharacterSplitter  # noqa: E402
from naive_rag.config import Settings  # noqa: E402
from naive_rag.embeddings import HashEmbedding  # noqa: E402
from naive_rag.generation import EchoChat  # noqa: E402
from naive_rag.pipeline import RAGPipeline  # noqa: E402
from naive_rag.vectorstore import MemoryVectorStore  # noqa: E402

SAMPLE_TEXT = """Acme Support Policy

Refunds are available within 30 days of purchase. To request a refund, contact
the support team with your order number. Approved refunds are returned to the
original payment method within 5 business days.

Shipping is free on all orders over 50 dollars. Standard delivery takes 3 to 5
business days. Express delivery arrives the next business day for an extra 15
dollars.

The support team is available Monday to Friday, 9am to 6pm Eastern Time. Live
chat is the fastest way to reach us. Email replies arrive within 24 hours.
"""


@pytest.fixture()
def settings() -> Settings:
    return Settings(
        embedding_provider="hash",
        llm_provider="echo",
        vector_store="memory",
        chunk_size=200,
        chunk_overlap=40,
        top_k=3,
        offline=True,
    )


@pytest.fixture()
def pipeline(settings: Settings) -> RAGPipeline:
    return RAGPipeline(
        settings=settings,
        embedder=HashEmbedding(dimensions=256),
        store=MemoryVectorStore(),
        generator=EchoChat(),
        splitter=RecursiveCharacterSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ),
    )


@pytest.fixture()
def sample_file(tmp_path: Path) -> Path:
    path = tmp_path / "policy.txt"
    path.write_text(SAMPLE_TEXT, encoding="utf-8")
    return path
