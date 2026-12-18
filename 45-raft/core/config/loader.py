from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from .presets import active_preset
from .schema import AppConfig


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> AppConfig:
    """Load a variant config.yaml, apply the model preset, then env overrides."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    preset = {k: v for k, v in active_preset().items()}
    raw["models"] = _deep_merge(preset, raw.get("models") or {})

    store = os.environ.get("RAG_STORE")
    if store:
        raw.setdefault("retrieval", {})["store"] = store

    cfg = AppConfig(**raw)
    if os.environ.get("MODEL_PRESET", "fake") == "fake":
        # fake models have no reranker cost; keep behaviour deterministic
        cfg.generation.temperature = 0.0
    return cfg
