"""Tests for the Cache-Augmented Generation template itself."""

from __future__ import annotations

import json
from pathlib import Path

from core.api.app_factory import build_runtime
from core.config.loader import load_config

CONFIG = "variants/t11_cache_augmented/config.yaml"


def _runtime():
    cfg = load_config(CONFIG)
    runtime = build_runtime(cfg)
    runtime.ingest.ingest_path(cfg.docs_path)
    runtime.cache.build(runtime.store.all_chunks())
    return runtime


def test_the_variant_enables_the_cache():
    cfg = load_config(CONFIG)
    assert cfg.cache.enabled is True
    assert cfg.cache.limit >= 1


def test_chat_is_served_from_the_cache(client_for):
    client = client_for(CONFIG)
    response = client.post("/chat", json={"query": "What is the price of NF-4471-B?"})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert "184.50" in body["answer"]
    assert body["cache"]["served_from_cache"] is True
    assert body["cache"]["prefix_hash"]


def test_chat_does_not_query_the_corpus_store(client_for, monkeypatch):
    client = client_for(CONFIG)

    def forbidden(*args, **kwargs):
        raise AssertionError("the query path must not read the corpus store")

    runtime = client.app.state.runtime
    monkeypatch.setattr(runtime.store, "sparse_search", forbidden)
    monkeypatch.setattr(runtime.store, "dense_search", forbidden)
    response = client.post("/chat", json={"query": "What is the price of NF-4471-B?"})
    assert response.status_code == 200


def test_the_cache_endpoint_reports_the_stats(client_for):
    client = client_for(CONFIG)
    body = client.get("/cache").json()
    assert body["entries"] > 0
    assert body["encodings"] == body["entries"]
    assert body["queries"] == 0


def test_refresh_reports_what_changed(client_for):
    client = client_for(CONFIG)
    response = client.post("/cache/refresh")
    assert response.status_code == 200
    body = response.json()
    assert body["unchanged"] == body["entries"]
    assert body["rebuilt"] == 0


def test_ingesting_refreshes_the_cache(client_for):
    client = client_for(CONFIG)
    response = client.post(
        "/ingest",
        json={"path": "data/generated/northwind/docs"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["cache"]["entries"] > 0


def test_out_of_scope_questions_are_refused(client_for):
    client = client_for(CONFIG)
    response = client.post("/chat", json={"query": "Who won the 2026 football World Cup?"})
    assert response.status_code == 200
    assert response.json()["refused"] is True


def test_the_evaluation_set_is_answered_correctly():
    cfg = load_config(CONFIG)
    runtime = _runtime()
    rows = [
        json.loads(line)
        for line in Path(cfg.eval_set).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    failures = []
    for row in rows:
        lookup = runtime.cache.lookup(row["question"], cfg.cache.limit)
        from core.retrieval.pipeline import RetrievalResult

        retrieval = RetrievalResult(
            hits=lookup.hits,
            stages={"cache_entries": lookup.scanned_entries},
            top_score=max((hit.score for hit in lookup.hits), default=0.0),
            refused=not lookup.hits,
        )
        answer = runtime.generator.generate(row["question"], retrieval)
        if row.get("out_of_scope"):
            if not answer.refused:
                failures.append(row["question"])
        elif str(row["expected"]).lower() not in answer.text.lower():
            failures.append(row["question"])
    assert failures == []


def test_the_corpus_is_encoded_once_for_the_whole_evaluation():
    runtime = _runtime()
    before = runtime.cache.stats()["builds"]
    for _ in range(5):
        runtime.cache.lookup("What is the price of NF-4471-B?", 5)
    stats = runtime.cache.stats()
    assert stats["builds"] == before
    assert stats["queries"] == 5
    assert stats["hits"] == 5
