from __future__ import annotations

import os
from typing import Any

FAKE: dict[str, Any] = {
    "chat": {"provider": "fake", "name": "fake-chat"},
    "embeddings": {"provider": "fake", "name": "fake-embed"},
    "reranker": {"provider": "fake", "name": "fake-rerank"},
    "nli": {"provider": "fake", "name": "fake-nli"},
    "vision": {"provider": "fake", "name": "fake-vision"},
}

HOSTED: dict[str, Any] = {
    "chat": {"provider": "openai", "name": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY"},
    "embeddings": {
        "provider": "openai",
        "name": "text-embedding-3-small",
        "api_key_env": "OPENAI_API_KEY",
    },
    "reranker": {"provider": "local", "name": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
    "nli": {"provider": "openai", "name": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY"},
    "vision": {"provider": "openai", "name": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY"},
}

LOCAL: dict[str, Any] = {
    "chat": {"provider": "ollama", "name": "llama3.1:8b"},
    "embeddings": {"provider": "local", "name": "BAAI/bge-small-en-v1.5"},
    "reranker": {"provider": "local", "name": "cross-encoder/ms-marco-MiniLM-L-6-v2"},
    "nli": {"provider": "local", "name": "cross-encoder/nli-deberta-v3-base"},
    "vision": {"provider": "ollama", "name": "llava:13b"},
}

PRESETS = {"fake": FAKE, "hosted": HOSTED, "local": LOCAL}


def active_preset() -> dict[str, Any]:
    name = os.environ.get("MODEL_PRESET", "fake").lower()
    if name not in PRESETS:
        raise ValueError(f"unknown MODEL_PRESET {name!r}; choose one of {sorted(PRESETS)}")
    return PRESETS[name]
