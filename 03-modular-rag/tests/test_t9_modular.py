"""Tests for the Modular RAG template itself."""

from __future__ import annotations

import json
from pathlib import Path

from core.api.app_factory import build_runtime
from core.config.loader import load_config

CONFIG = "variants/t9_modular/config.yaml"
STAGE_ORDER = ["routing", "retrieval", "reasoning", "generation", "postprocess"]


def test_the_variant_declares_all_five_stages():
    cfg = load_config(CONFIG)
    assert cfg.modular.enabled
    assert list(cfg.modular.assembly) == STAGE_ORDER


def test_the_variant_ships_three_profiles():
    cfg = load_config(CONFIG)
    assert set(cfg.modular.profiles) == {"fast", "balanced", "accurate"}
    for name, assembly in cfg.modular.profiles.items():
        assert set(assembly) == set(cfg.modular.assembly), name


def test_chat_runs_the_modular_pipeline(client_for):
    client = client_for(CONFIG)
    response = client.post("/chat", json={"query": "What is the price of NF-4471-B?"})
    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "retrieve"
    assert [step["stage"] for step in body["modules"]] == STAGE_ORDER
    assert body["citations"]


def test_chat_can_select_a_profile(client_for):
    client = client_for(CONFIG)
    response = client.post(
        "/chat",
        json={"query": "What is the price of NF-4471-B?", "profile": "fast"},
    )
    assert response.status_code == 200
    modules = {step["stage"]: step["module"] for step in response.json()["modules"]}
    assert modules["retrieval"] == "dense"
    assert modules["generation"] == "concise"


def test_the_accurate_profile_selects_the_other_modules(client_for):
    client = client_for(CONFIG)
    response = client.post(
        "/chat",
        json={"query": "What is the price of NF-4471-B?", "profile": "accurate"},
    )
    assert response.status_code == 200
    modules = {step["stage"]: step["module"] for step in response.json()["modules"]}
    assert modules["routing"] == "llm"
    assert modules["retrieval"] == "hybrid_rerank"
    assert modules["postprocess"] == "verify"


def test_an_unknown_profile_is_rejected(client_for):
    client = client_for(CONFIG)
    response = client.post("/chat", json={"query": "hello", "profile": "does-not-exist"})
    assert response.status_code == 400


def test_the_modules_endpoint_lists_the_catalogue(client_for):
    client = client_for(CONFIG)
    body = client.get("/modules").json()
    assert body["stages"] == STAGE_ORDER
    assert any(entry["name"] == "hybrid_rerank" for entry in body["modules"])


def test_the_profiles_endpoint_lists_the_assemblies(client_for):
    client = client_for(CONFIG)
    body = client.get("/profiles").json()
    assert body["default"]["retrieval"] == "hybrid"
    assert body["profiles"]["accurate"]["postprocess"] == "verify"


def test_out_of_scope_questions_are_refused(client_for):
    client = client_for(CONFIG)
    response = client.post("/chat", json={"query": "Who won the 2026 football World Cup?"})
    assert response.status_code == 200
    assert response.json()["refused"] is True


def test_the_evaluation_set_is_answered_correctly():
    cfg = load_config(CONFIG)
    runtime = build_runtime(cfg)
    runtime.ingest.ingest_path(cfg.docs_path)
    rows = [
        json.loads(line)
        for line in Path(cfg.eval_set).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failures = []
    for row in rows:
        ctx = runtime.modular.run(row["question"])
        if row.get("out_of_scope"):
            if not ctx.refused:
                failures.append(row["question"])
        elif str(row["expected"]).lower() not in ctx.text.lower():
            failures.append(row["question"])
    assert failures == []
