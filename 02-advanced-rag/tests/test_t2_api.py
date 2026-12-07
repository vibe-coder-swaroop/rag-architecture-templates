def test_t2_filters_by_document_type(client_for):
    client = client_for("variants/t2_advanced/config.yaml")
    response = client.post(
        "/chat",
        json={"query": "What is the price of NF-4471-B?", "filters": {"doc_type": "catalogue"}},
    )
    assert response.status_code == 200
    assert response.json()["citations"]
