"""Naive RAG — the baseline retrieval-augmented generation pipeline.

A clean, dependency-light reference implementation of the classic RAG loop:

    load -> chunk -> embed -> store  (indexing)
    embed(query) -> retrieve -> prompt -> generate  (querying)

Every stage is behind a small Protocol so it can be swapped for a different
vector database, embedding provider or LLM without touching the pipeline.
"""

__version__ = "1.0.0"

from naive_rag.config import Settings, get_settings
from naive_rag.schemas import (
    Chunk,
    Citation,
    Document,
    IngestReport,
    RAGResponse,
    SearchHit,
)
from naive_rag.pipeline import RAGPipeline, build_pipeline

__all__ = [
    "Settings",
    "get_settings",
    "Document",
    "Chunk",
    "Citation",
    "SearchHit",
    "RAGResponse",
    "IngestReport",
    "RAGPipeline",
    "build_pipeline",
    "__version__",
]
