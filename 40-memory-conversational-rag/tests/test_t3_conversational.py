def test_handoff_on_request(client_for):
    client = client_for("variants/t3_conversational/config.yaml")
    response = client.post("/chat", json={"query": "I want a human agent", "session_id": "a"})
    assert response.json()["handoff"] is True


def test_sessions_do_not_leak(client_for):
    client = client_for("variants/t3_conversational/config.yaml")
    client.post("/chat", json={"query": "Tell me about NF-4471-B", "session_id": "one"})
    response = client.post("/chat", json={"query": "What is its price?", "session_id": "two"})
    assert "NF-4471-B" not in response.json().get("rewritten_query", "")


def test_unsigned_whatsapp_request_is_rejected(client_for):
    client = client_for("variants/t3_conversational/config.yaml")
    assert client.post("/webhook/whatsapp", content=b"{}").status_code == 403
