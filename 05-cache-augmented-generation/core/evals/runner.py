from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from core.api.app_factory import build_runtime
from core.config.loader import load_config
from core.evals.metrics import mean, percentile, recall_at_k, reciprocal_rank
from core.evals.report import write_report
from core.retrieval.pipeline import RetrievalResult
from core.store.base import Filters

# Expected answer values for the variant currently being evaluated.
_EXPECTED_VALUES: list[str] = []

VARIANTS = {
    "t11": "t11_cache_augmented",
}


def build_gold_index(store) -> dict[str, list[str]]:
    """Map each answer value to the chunk ids that contain it.

    The generated evaluation sets state the expected answer but not the chunk
    ids, so the gold set is derived from the indexed corpus: a chunk is gold
    when its text contains the expected value. Recall and MRR then measure
    whether retrieval surfaced the passage that actually holds the answer,
    instead of reporting a structural zero.
    """
    index: dict[str, list[str]] = {}
    for chunk in store.all_chunks():
        text = chunk.text.lower()
        for value in _EXPECTED_VALUES:
            if value in text:
                index.setdefault(value, []).append(chunk.chunk_id)
    return index


def _gold_for(row: dict, gold_index: dict[str, list[str]]) -> list[str]:
    explicit = row.get("gold_chunk_ids") or []
    if explicit:
        return list(explicit)
    expected = str(row.get("expected", "")).strip().lower()
    if not expected:
        return []
    return gold_index.get(expected, [])


def run_variant(short: str) -> dict:
    name = VARIANTS[short]
    cfg = load_config(f"variants/{name}/config.yaml")
    runtime = build_runtime(cfg)
    runtime.ingest.ingest_path(cfg.docs_path)
    # The whole point of this architecture: the corpus is encoded once, here,
    # and every question below is answered from that cached encoding.
    if runtime.cache is not None:
        runtime.cache.build(runtime.store.all_chunks())

    dataset = Path(cfg.eval_set)
    rows = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    global _EXPECTED_VALUES
    _EXPECTED_VALUES = sorted(
        {str(row.get("expected", "")).strip().lower() for row in rows if row.get("expected")},
        key=len,
        reverse=True,
    )
    gold_index = build_gold_index(runtime.store)
    recalls, mrrs, latencies = [], [], []
    refusals = 0
    oos_count = 0
    failures: list[dict] = []

    for row in rows:
        question = row["question"]
        started = time.perf_counter()
        # Mirror the precedence the API uses: the agent routes first and may
        # delegate to SQL itself, so a variant with both enabled must not be
        # evaluated as if every question were a database question.
        from_corpus = True
        if cfg.agent.enabled and runtime.agent is not None:
            agent_result = runtime.agent.run(question, Filters())
            refused = False
            retrieved = [c["chunk_id"] for c in agent_result.citations]
            answer = agent_result.answer
        elif cfg.sql.enabled and runtime.sql is not None:
            sql_result = runtime.sql.ask(question, admin=True)
            refused = sql_result.blocked
            # A database answer is not retrieved from the corpus, so retrieval
            # metrics do not apply to it.
            retrieved = []
            from_corpus = False
            answer = sql_result.answer
        elif runtime.cache is not None:
            lookup = runtime.cache.lookup(question, cfg.cache.limit)
            retrieval = RetrievalResult(
                hits=lookup.hits,
                stages={"cache_entries": lookup.scanned_entries, "cache_hits": len(lookup.hits)},
                top_score=max((hit.score for hit in lookup.hits), default=0.0),
                refused=not lookup.hits,
            )
            generated = runtime.generator.generate(question, retrieval)
            refused = generated.refused
            retrieved = retrieval.chunk_ids
            answer = generated.text
        else:
            retrieval = runtime.retrieval.retrieve(question, Filters())
            generated = runtime.generator.generate(question, retrieval)
            refused = generated.refused
            retrieved = retrieval.chunk_ids
            answer = generated.text

        latencies.append((time.perf_counter() - started) * 1000)
        gold = _gold_for(row, gold_index)
        if gold and from_corpus:
            recalls.append(recall_at_k(retrieved, gold, cfg.retrieval.k_final))
            mrrs.append(reciprocal_rank(retrieved, gold))
        if row.get("out_of_scope"):
            oos_count += 1
            refusals += int(refused)

        expected = str(row.get("expected", "")).lower()
        passed = (not expected) or expected in answer.lower()
        if row.get("out_of_scope"):
            passed = refused
        if not passed:
            failures.append(
                {"question": question, "reason": "expected answer/refusal missing", "retrieved": retrieved}
            )

    # A metric with no labelled questions is undefined, not zero. Reporting
    # 0.0 would read as "retrieval failed" when it was never measured.
    metrics: dict[str, float | int | None] = {}
    metrics["recall_at_5"] = mean(recalls) if recalls else None
    metrics["mrr"] = mean(mrrs) if mrrs else None
    if runtime.cache is not None:
        # The headline numbers of this architecture: the corpus was encoded
        # once, and every question was answered from that encoding.
        cache_stats = runtime.cache.stats()
        queries = cache_stats["queries"]
        metrics["cache_hit_rate"] = cache_stats["hits"] / queries if queries else None
        metrics["cache_encodings"] = cache_stats["encodings"]
        metrics["cache_entries"] = cache_stats["entries"]
    metrics["out_of_scope_refusal_rate"] = refusals / oos_count if oos_count else 1.0
    metrics["p50_latency_ms"] = percentile(latencies, 0.50)
    metrics["p95_latency_ms"] = percentile(latencies, 0.95)
    metrics["questions"] = len(rows)
    metrics["failures"] = len(failures)
    report_path = f"variants/{name}/evals/report.md"
    write_report(report_path, f"{short.upper()} evaluation report", cfg.config_hash(), metrics, failures)
    print(json.dumps({"variant": short, "report": report_path, "metrics": metrics}, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True, choices=[*VARIANTS, "all"])
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()
    targets = list(VARIANTS) if args.variant == "all" else [args.variant]
    for target in targets:
        run_variant(target)


if __name__ == "__main__":
    main()
