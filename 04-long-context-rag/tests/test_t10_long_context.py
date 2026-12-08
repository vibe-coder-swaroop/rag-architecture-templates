"""Tests for the Long-Context RAG template itself."""

from __future__ import annotations

import json
from pathlib import Path

from core.api.app_factory import build_runtime
from core.config.loader import load_config
from core.retrieval.pipeline import RetrievalResult
from core.store.base import Filters

CONFIG = "variants/t10_long_context/config.yaml"


def _runtime():
    cfg = load_config(CONFIG)
    runtime = build_runtime(cfg)
    runtime.ingest.ingest_path(cfg.docs_path)
    return runtime


def _answer(runtime, question: str):
    packed = runtime.long_context.retrieve(question, Filters())
    result = RetrievalResult(
        hits=packed.hits,
        stages=packed.stages,
        top_score=packed.top_score,
        refused=packed.refused,
    )
    return packed, runtime.generator.generate(question, result)


def test_the_variant_enables_long_context():
    cfg = load_config(CONFIG)
    assert cfg.long_context.enabled is True
    assert cfg.long_context.max_documents >= 1
    assert cfg.generation.context_max_chars >= cfg.long_context.max_chars


def test_chat_answers_from_the_whole_document(client_for):
    client = client_for(CONFIG)
    response = client.post(
        "/chat",
        json={"query": "How many hours may a cold-chain shipment spend in transit?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert "48 hours" in body["answer"]
    assert body["citations"]
    assert body["documents"]
    assert body["context_tokens"] > 0


def test_chat_reports_what_it_packed(client_for):
    client = client_for(CONFIG)
    response = client.post(
        "/chat",
        json={"query": "What is the maximum weight of a single carton?"},
    )
    body = response.json()
    assert body["truncated"] is False
    assert body["stages"]["packed"] > 0
    assert body["documents"][0]["file"].endswith("operations-manual.md")


def test_the_context_endpoint_shows_the_packed_context(client_for):
    client = client_for(CONFIG)
    response = client.post(
        "/context",
        json={"query": "How long may a pallet wait in the loading bay?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["chunks"]
    assert body["documents"][0]["doc_id"]
    assert body["context_chars"] > 0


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
        _, answer = _answer(runtime, row["question"])
        if row.get("out_of_scope"):
            if not answer.refused:
                failures.append(row["question"])
        elif str(row["expected"]).lower() not in answer.text.lower():
            failures.append(row["question"])
    assert failures == []


def test_the_answer_comes_with_the_rest_of_the_document():
    """The point of the architecture: the answer arrives with the rest of the
    document, not as an isolated chunk."""
    runtime = _runtime()
    packed = runtime.long_context.retrieve("Who signs off a shipment over 500 kg?", Filters())
    text = " ".join(hit.chunk.text for hit in packed.hits)
    assert "logistics director" in text
    # Procedures from other sections of the same document come along too.
    assert "48 hours" in text
    assert "5000 pounds" in text
