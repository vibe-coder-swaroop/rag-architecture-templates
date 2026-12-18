from core.config.loader import load_config

CONFIG = "variants/t52_recursive_summary/config.yaml"


def test_variant_selects_the_expected_architecture():
    cfg = load_config(CONFIG)
    assert cfg.strategy.enabled is True
    assert cfg.strategy.kind == "recursive_summary"


def test_architecture_chat_answers_with_citations(client_for):
    client = client_for(CONFIG)
    response = client.post("/chat", json={"query": "What is the price of NF-4471-B?"})
    assert response.status_code == 200
    body = response.json()
    assert body["architecture"] == "recursive_summary"
    assert body["refused"] is False
    assert "184.50" in body["answer"]
    assert body["citations"]
    assert body["steps"]
    assert body["details"]["summary_levels"] == 3


def test_derived_index_is_prepared(client_for):
    client = client_for(CONFIG)
    body = client.get("/architecture").json()
    assert body["strategy"] == "recursive_summary"
    assert body["index"]


def test_out_of_scope_is_refused(client_for):
    client = client_for(CONFIG)
    body = client.post("/chat", json={"query": "Who won the 2026 football World Cup?"}).json()
    assert body["refused"] is True


def test_health_reports_the_variant(client_for):
    client = client_for(CONFIG)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["variant"] == "t52"
    assert body["chunks"] > 0
