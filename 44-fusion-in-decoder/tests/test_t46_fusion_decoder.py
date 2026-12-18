from core.config.loader import load_config

CONFIG = "variants/t46_fusion_decoder/config.yaml"


def test_variant_selects_the_expected_architecture():
    cfg = load_config(CONFIG)
    assert cfg.strategy.enabled is True
    assert cfg.strategy.kind == "fusion_in_decoder"


def test_architecture_chat_answers_with_citations(client_for):
    client = client_for(CONFIG)
    response = client.post("/chat", json={"query": "What is the price of NF-4471-B?"})
    assert response.status_code == 200
    body = response.json()
    assert body["architecture"] == "fusion_in_decoder"
    assert body["refused"] is False
    assert "184.50" in body["answer"]
    assert body["citations"]
    assert body["steps"]
    assert body["details"]["early_concatenation"] is False


def test_derived_index_is_prepared(client_for):
    client = client_for(CONFIG)
    body = client.get("/architecture").json()
    assert body["strategy"] == "fusion_in_decoder"
    assert body["index"]


def test_out_of_scope_is_refused(client_for):
    client = client_for(CONFIG)
    body = client.post("/chat", json={"query": "Who won the 2026 football World Cup?"}).json()
    assert body["refused"] is True


def test_health_reports_the_variant(client_for):
    client = client_for(CONFIG)
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["variant"] == "t46"
    assert body["chunks"] > 0
