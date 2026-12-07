from core.api.app_factory import build_runtime
from core.config import load_config
from core.store.base import Filters

cfg = load_config("variants/t2_advanced/config.yaml")
rt = build_runtime(cfg)
rt.ingest.ingest_path(cfg.docs_path)

for name, overrides in {
    "dense": {"mode": "dense", "rerank": False},
    "hybrid": {"mode": "hybrid", "rerank": False},
    "hybrid_rerank": {"mode": "hybrid", "rerank": True},
}.items():
    result = rt.retrieval.retrieve("What is the price of NF-4471-B?", Filters(), overrides)
    print(name, result.chunk_ids, result.top_score)
