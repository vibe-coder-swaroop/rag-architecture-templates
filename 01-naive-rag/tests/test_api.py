"""API contract tests using FastAPI's TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from naive_rag import api


@pytest.fixture()
def client():
    return TestClient(api.app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_openapi_schema_builds(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "/query" in response.json()["paths"]


def test_ingest_rejects_empty_paths(client):
    response = client.post("/ingest", json={"paths": []})
    assert response.status_code == 422 or response.status_code == 400


def test_query_validates_payload(client):
    response = client.post("/query", json={"question": ""})
    assert response.status_code == 422
