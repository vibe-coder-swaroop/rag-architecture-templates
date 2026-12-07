from core.api.app_factory import build_runtime
from core.config import load_config


def test_table_and_scan_paths_are_ingested():
    cfg = load_config("variants/t5_document_heavy/config.yaml")
    rt = build_runtime(cfg)
    report = rt.ingest.ingest_path(cfg.docs_path)
    assert report.routes["table"] >= 1
    assert report.routes["scan"] >= 1
    assert any(c.kind == "table" for c in rt.store.all_chunks())
