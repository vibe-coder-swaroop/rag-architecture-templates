from core.adapters.impl.fake_models import FakeChat, FakeEmbedder, FakeEntailment, FakeReranker


def test_fake_embeddings_are_deterministic():
    model = FakeEmbedder()
    assert model.embed(["hello"])[0] == model.embed(["hello"])[0]
    assert len(model.embed(["hello"])[0]) == model.dim


def test_fake_reranker_prefers_exact_code():
    scores = FakeReranker().score("NF-4471-B price", ["unrelated text", "NF-4471-B costs £184.50"])
    assert scores[1] > scores[0]


def test_fake_nli_checks_numbers():
    nli = FakeEntailment()
    assert nli.entails("Price is £184.50.", "Price is £184.50.") > nli.entails(
        "Price is £184.50.", "Price is £999."
    )


def test_fake_chat_answers_with_citation():
    system = "TASK: ANSWER\nCONTEXT:\n[c1] NF-1 costs £10."
    answer = FakeChat().complete(system, [{"role": "user", "content": "What does NF-1 cost?"}])
    assert "[c1]" in answer.text
