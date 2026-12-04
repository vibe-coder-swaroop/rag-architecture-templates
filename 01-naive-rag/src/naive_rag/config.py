"""Central configuration.

All settings are environment-driven (12-factor). Copy .env.example to .env
and edit, or export the variables directly. Every value has a sane default so
the project starts with zero configuration.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the Naive RAG pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="RAG_",
        extra="ignore",
    )

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------
    # openai | ollama | hash
    # "hash" is a deterministic offline embedder: no network, no API key.
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str = ""
    embedding_dimensions: int = 1536
    embedding_batch_size: int = 64
    embedding_timeout: float = 60.0

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    # openai | ollama | echo
    # "echo" is a deterministic offline generator used for tests and demos.
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_temperature: float = 0.0
    llm_max_tokens: int = 800
    llm_timeout: float = 120.0

    # ------------------------------------------------------------------
    # Chunking
    # ------------------------------------------------------------------
    # Sizes are in characters. ~2000 chars ~= 500 tokens for English prose.
    # 2026 benchmarks favour boring recursive splitting over semantic chunking.
    chunk_size: int = 2000
    chunk_overlap: int = 300
    chunk_separators: str = "\n\n\n\n\n\n\n"

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    top_k: int = 4
    # Drop hits scoring below this cosine similarity (0 disables the filter).
    min_score: float = 0.0

    # ------------------------------------------------------------------
    # Vector store
    # ------------------------------------------------------------------
    # chroma | memory
    vector_store: str = "chroma"
    chroma_persist_dir: str = "./data/chroma"
    collection_name: str = "naive-rag"

    # ------------------------------------------------------------------
    # Server
    # ------------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_title: str = "Naive RAG API"
    api_version: str = "1.0.0"
    cors_origins: str = "*"

    # ------------------------------------------------------------------
    # Runtime
    # ------------------------------------------------------------------
    # Force the offline (hash + echo) stack regardless of provider settings.
    offline: bool = False
    log_level: str = "INFO"

    @field_validator("embedding_provider", "llm_provider", "vector_store")
    @classmethod
    def _known_provider(cls, value: str) -> str:
        allowed = {
            "embedding_provider": {"openai", "ollama", "hash"},
            "llm_provider": {"openai", "ollama", "echo"},
            "vector_store": {"chroma", "memory"},
        }
        return value

    @property
    def separators(self) -> list[str]:
        """Ordered separators used by the recursive splitter.

        The raw string is split on a literal pipe character so that the
        separators themselves may contain newlines.
        """
        if not self.chunk_separators:
            return ["\n\n", "\n", ". ", " ", ""]
        return self.chunk_separators.split("|")

    @property
    def cors_origin_list(self) -> list[str]:
        raw = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return raw or ["*"]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
