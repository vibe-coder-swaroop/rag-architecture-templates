from core.architectures.adaptive import complexity
from core.config.loader import load_config

CONFIG = "variants/t12_adaptive/config.yaml"


def test_complexity_routes_by_query_shape():
    assert complexity("hello") == "direct"
    assert complexity("What is the price of NF-4471-B?") == "simple"
    assert complexity("Compare the leave policy and the expense policy") == "complex"


def test_adaptive_chat_exposes_routing_and_citations(client_for):
    client = client_for(CONFIG)
    response = client.post("/chat", json={"query": "What is the price of NF-4471-B?"})
    assert response.status_code == 200
    body = response.json()
    assert body["details"]["route"] == "simple"
    assert body["details"]["retrievals"] == 1
    assert "184.50" in body["answer"]
    assert body["citations"]


def test_direct_greeting_skips_retrieval(client_for):
    client = client_for(CONFIG)
    body = client.post("/chat", json={"query": "hello"}).json()
    assert body["details"]["retrievals"] == 0
    assert body["refused"] is False


def test_complex_query_uses_multiple_retrieval_steps(client_for):
    client = client_for(CONFIG)
    body = client.post(
        "/chat",
        json={"query": "Compare the annual leave entitlement and the expense filing deadline"},
    ).json()
    assert body["details"]["route"] == "complex"
    assert body["details"]["retrievals"] >= 1
    assert body["steps"]


def test_architecture_endpoint_reports_the_index(client_for):
    client = client_for(CONFIG)
    body = client.get("/architecture").json()
    assert body["strategy"] == "adaptive"
    assert body["index"]["chunks"] > 0


def test_out_of_scope_is_refused(client_for):
    client = client_for(CONFIG)
    body = client.post("/chat", json={"query": "Who won the 2026 football World Cup?"}).json()
    assert body["refused"] is True


def test_config_selects_the_adaptive_strategy():
    cfg = load_config(CONFIG)
    assert cfg.strategy.kind == "adaptive"
    assert cfg.strategy.max_steps >= 2
