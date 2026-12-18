from core.adapters.impl.fake_models import FakeEmbedder, FakeReranker
from core.config.schema import AppConfig
from core.retrieval.pipeline import RetrievalPipeline
from core.store.base import Chunk, Filters
from core.store.memory_store import MemoryStore


def test_hybrid_retrieval_finds_exact_part_number():
    cfg = AppConfig(variant="test")
    embed = FakeEmbedder()
    store = MemoryStore("test", embed.dim)
    chunks = [
        Chunk("a", "NF-4471-B costs £184.50", "a", "catalogue.md"),
        Chunk("b", "general valve information", "b", "other.md"),
    ]
    store.upsert(chunks, embed.embed([c.text for c in chunks]))
    pipeline = RetrievalPipeline(cfg, store, embed, FakeReranker())
    result = pipeline.retrieve("price NF-4471-B", Filters())
    assert result.hits[0].chunk.chunk_id == "a"


def test_numeric_query_boosts_table():
    cfg = AppConfig(variant="test")
    cfg.retrieval.numeric_boost_tables = 0.5
    embed = FakeEmbedder()
    store = MemoryStore("test", embed.dim)
    chunks = [
        Chunk("a", "NF-1 price £10", "a", "a.md", kind="text"),
        Chunk("b", "NF-1 price £10", "b", "b.json", kind="table"),
    ]
    store.upsert(chunks, embed.embed([c.text for c in chunks]))
    result = RetrievalPipeline(cfg, store, embed, FakeReranker()).retrieve("NF-1 £10")
    assert result.hits[0].chunk.kind == "table"
