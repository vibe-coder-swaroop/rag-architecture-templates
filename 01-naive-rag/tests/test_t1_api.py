def test_t1_chat_has_citation(client_for):
    client = client_for("variants/t1_starter/config.yaml")
    response = client.post("/chat", json={"query": "What is the price of NF-4471-B?"})
    assert response.status_code == 200
    data = response.json()
    assert "184.50" in data["answer"]
    assert data["citations"]
