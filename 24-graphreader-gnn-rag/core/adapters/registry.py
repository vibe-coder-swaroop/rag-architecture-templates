from __future__ import annotations

import os

from ..config.schema import ModelRef
from .base import ChatLLM, Embedder, Entailment, Reranker


def _key(ref: ModelRef) -> str | None:
    return os.environ.get(ref.api_key_env) if ref.api_key_env else None


def build_llm(ref: ModelRef) -> ChatLLM:
    if ref.provider == "fake":
        from .impl.fake_models import FakeChat

        return FakeChat(ref.name)
    if ref.provider == "openai":
        from .impl.openai_models import OpenAIChat

        return OpenAIChat(ref.name, api_key=_key(ref), base_url=ref.base_url or os.environ.get("OPENAI_BASE_URL"))
    if ref.provider == "anthropic":
        from .impl.openai_models import OpenAIChat  # anthropic-compatible gateway

        base = ref.base_url or os.environ.get("ANTHROPIC_BASE_URL")
        return OpenAIChat(ref.name, api_key=_key(ref), base_url=base)
    if ref.provider == "ollama":
        from .impl.ollama_models import OllamaChat

        return OllamaChat(ref.name, base_url=ref.base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
    raise ValueError(f"unsupported chat provider {ref.provider!r}")


def build_embedder(ref: ModelRef) -> Embedder:
    if ref.provider == "fake":
        from .impl.fake_models import FakeEmbedder

        return FakeEmbedder(ref.name)
    if ref.provider == "openai":
        from .impl.openai_models import OpenAIEmbed

        return OpenAIEmbed(ref.name, api_key=_key(ref), base_url=ref.base_url or os.environ.get("OPENAI_BASE_URL"))
    if ref.provider == "ollama":
        from .impl.ollama_models import OllamaEmbed

        return OllamaEmbed(ref.name, base_url=ref.base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
    if ref.provider == "local":
        from .impl.local_models import SentenceTransformerEmbed

        return SentenceTransformerEmbed(ref.name)
    raise ValueError(f"unsupported embedding provider {ref.provider!r}")


def build_reranker(ref: ModelRef | None) -> Reranker | None:
    if ref is None:
        return None
    if ref.provider == "fake":
        from .impl.fake_models import FakeReranker

        return FakeReranker(ref.name)
    from .impl.local_models import CrossEncoderReranker

    return CrossEncoderReranker(ref.name)


def build_nli(ref: ModelRef | None) -> Entailment | None:
    if ref is None:
        return None
    if ref.provider == "fake":
        from .impl.fake_models import FakeEntailment

        return FakeEntailment(ref.name)
    if ref.provider == "local":
        from .impl.local_models import CrossEncoderNLI

        return CrossEncoderNLI(ref.name)
    from .impl.openai_models import LLMJudgeEntailment

    return LLMJudgeEntailment(build_llm(ref))
