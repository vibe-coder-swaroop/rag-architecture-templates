from core.adapters.impl.fake_models import FakeChat, FakeEmbedder
from core.config.schema import AppConfig
from core.ingest.pipeline import IngestPipeline
from core.store.memory_store import MemoryStore


def test_ingest_is_idempotent(tmp_path):
    (tmp_path / "a.md").write_text("NF-1 costs £10.", encoding="utf-8")
    cfg = AppConfig(variant="test", docs_path=str(tmp_path))
    embed = FakeEmbedder()
    store = MemoryStore("test", embed.dim)
    pipeline = IngestPipeline(cfg, store, embed, FakeChat())
    first = pipeline.ingest_path(tmp_path)
    second = pipeline.ingest_path(tmp_path)
    assert first.chunks_written == 1
    assert second.chunks_written == 0
    assert second.skipped_unchanged == 1


def test_ingest_deletion_propagates(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("temporary document", encoding="utf-8")
    cfg = AppConfig(variant="test", docs_path=str(tmp_path))
    embed = FakeEmbedder()
    store = MemoryStore("test", embed.dim)
    pipeline = IngestPipeline(cfg, store, embed, FakeChat())
    pipeline.ingest_path(tmp_path)
    path.unlink()
    report = pipeline.ingest_path(tmp_path)
    assert report.chunks_deleted == 1
    assert store.count() == 0
