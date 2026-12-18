from core.adapters.impl.fake_models import FakeChat
from core.config.schema import AppConfig
from core.generation.generate import Generator
from core.retrieval.pipeline import RetrievalResult
from core.store.base import Chunk, Hit


def test_answer_maps_citation_to_real_chunk():
    cfg = AppConfig(variant="test")
    hit = Hit(Chunk("x", "NF-1 costs £10.", "d", "catalogue.md", page=3), 0.9)
    answer = Generator(cfg, FakeChat()).generate(
        "What does NF-1 cost?",
        RetrievalResult([hit], top_score=0.9),
    )
    assert answer.citations[0].chunk_id == "x"
    assert answer.citations[0].page == 3


def test_refusal_when_retrieval_refused():
    cfg = AppConfig(variant="test")
    answer = Generator(cfg, FakeChat()).generate(
        "Who won football?",
        RetrievalResult(refused=True),
    )
    assert answer.refused
