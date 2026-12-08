# 05 Cache-Augmented Generation

**The corpus is encoded once, and every later query reuses that encoding.**

Cache-augmented generation replaces query-time retrieval with index-time encoding. Instead of
searching the corpus on every question, the corpus is processed once when it is indexed, and
each query is answered from that processed form. The query never re-reads the corpus.

Template **05 of 52** in the
[RAG Architecture Templates](https://github.com/vibe-coder-swaroop/rag-architecture-templates)
collection. One folder per RAG architecture, each independently deployable and sellable.

---

## What this template does

- A content-addressed corpus cache: build once, reuse for every query
- Staleness detection by content hash, so a changed document is rebuilt and a deleted one is dropped
- A refresh that rebuilds **only** what changed, and reports what it did
- `GET /cache` for the cache state, `POST /cache/refresh` to rebuild it on demand
- Every answer reports the prefix hash it was served under, so a provider's own prefix cache can hit
- An evaluation that reports how many times the corpus was encoded: once

---

## Architecture

Same shared engine as every other template, vendored into this folder so it runs standalone.
This template adds one package to it: `core/cache/`.

```
core/
  config/         schema.py, loader.py, presets.py  - typed config, YAML loading, model presets
  adapters/       base.py, registry.py, impl/        - ChatLLM, Embedder, Reranker, Entailment
  store/          base.py, memory_store.py,
                  chroma_store.py, qdrant_store.py, bm25.py
  ingest/         loaders.py, triage.py, chunker.py, contextual.py, pipeline.py
  retrieval/      pipeline.py, fusion.py             - dense/sparse search, RRF, reranking
  generation/     prompts.py, guardrails.py, generate.py
  memory/         session.py, rewrite.py             - session state, follow-up rewriting
  sql/            schema_index.py, validate.py, execute.py, agent_sql.py
  agent/          graph.py, limits.py                - the agent state machine and its budgets
  verify/         claims.py, entail.py, audit.py     - claim decomposition, NLI, audit trail
  tenancy/        auth.py, rbac.py, pii.py, sync.py   - JWT, RBAC, redaction, tenant lifecycle
  observability/  logging.py, cost.py, traces.py
  evals/          metrics.py, runner.py, report.py   - recall, MRR, refusal rate, latency
  api/            app_factory.py, schemas.py, deps.py - the FastAPI app
  cache/          THE CACHE - this template's addition
    base.py       CacheEntry, CacheLookup, CacheReport, the PrefixCache interface
    local.py      LocalPrefixCache - the offline implementation
variants/t11_cache_augmented/
  config.yaml     - the only file that distinguishes this template
  main.py         - creates the app from that config
```

Three interfaces do all the work. Implement one and swap it in:

| Interface | Where | Implementations shipped |
|---|---|---|
| `ChatLLM` | `core/adapters/base.py` | fake, OpenAI, Anthropic, Ollama |
| `Embedder` | `core/adapters/base.py` | fake, sentence-transformers, OpenAI |
| `VectorStore` | `core/store/base.py` | memory, Chroma, Qdrant |

---

## What is real, and what is a stand-in

Be clear about this, because it decides what you have to build.

**Real, and the hard part to get right:** the cache *lifecycle*. Build once, reuse many times,
detect a stale entry by content hash, rebuild only what changed, drop what was deleted, and
report what the cache is holding. That is the part that is easy to get subtly wrong, and it is
implemented and tested here.

**A stand-in:** the cached artifact itself. In production this holds the model's key and value
tensors for the corpus prefix, so the corpus is encoded once and the query attends over those
tensors without the corpus being encoded again. The offline implementation holds the term
profile of the corpus instead, because the offline model has no attention.

The seam is deliberate. `core/cache/base.py` defines `PrefixCache` with four methods.
Back it with vLLM or TGI's prefix caching and the pipeline around it does not change.

---

## Quick start

```bash
git clone https://github.com/vibe-coder-swaroop/rag-architecture-templates
cd rag-architecture-templates/05-cache-augmented-generation

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make bootstrap      # installs, generates the synthetic corpus
```

The **fake** preset is the default: a deterministic in-process LLM, embedder, reranker and NLI
model. Everything runs offline with no API key, no Docker and no external services.

```bash
make test           # pytest
make eval           # run the evaluation set for this variant
make run            # serve on port 8011
```

Index the corpus before you ask anything. The cache is built when the corpus is indexed, which
is the whole point of the architecture:

```bash
curl -X POST http://localhost:8011/ingest -H 'content-type: application/json' -d '{"path": "data/generated/northwind/docs"}'
curl -X POST http://localhost:8011/chat   -H 'content-type: application/json' -d '{"query": "What is the price of NF-4471-B?"}'
```

### With real models

```bash
export MODEL_PRESET=hosted
export OPENAI_API_KEY=sk-...
make eval
```

`MODEL_PRESET=local` uses Ollama and sentence-transformers. The interface is identical, so
no code changes are needed.

---

## HTTP API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe and index size |
| `GET` | `/cache` | What the cache holds, and how it has been used |
| `POST` | `/cache/refresh` | Rebuild the cache, reusing what has not changed |
| `POST` | `/ingest` | Index a path, and refresh the cache with it |
| `POST` | `/chat` | Ask a question, answered from the cache |

Interactive docs at `http://localhost:8011/docs`.

```json
{
  "answer": "NF-4471-B is a stainless steel pressure valve rated to 16 bar. Its list price is £184.50. [c1]",
  "refused": false,
  "cache": {
    "served_from_cache": true,
    "prefix_hash": "3f9c1d2ab0e4c7d1",
    "scanned_entries": 25,
    "documents": 2
  }
}
```

The prefix hash is the fingerprint of the cached prefix the answer was served under. Two
questions that select the same documents produce the same hash, which is what lets a provider's
own prefix cache hit between them.

---

## Configuration

Everything is set in `variants/t11_cache_augmented/config.yaml`. Nothing is hardcoded.

```yaml
variant: t11
title: Cache-Augmented Generation
eval_set: evals/t11.jsonl
cache:
  enabled: true
  # How many cached entries a query takes.
  limit: 5
  # true hands the whole cached corpus to the model, which is the purest form
  # of cache-augmented generation.
  attend_all: false
  k1: 1.5
  b: 0.75
```

`cache.attend_all: true` switches from "serve the top `limit` cached entries" to
"serve the entire cached corpus", which is what a real prefix KV cache does. It is more faithful
to the architecture and it costs the whole corpus in prompt tokens.

---

## Evaluation

Each template ships an evaluation set and a runner that produces real numbers.

```bash
make eval
```

| metric | meaning |
|---|---|
| `recall_at_5` | share of questions whose answer-bearing passage was retrieved in the top 5 |
| `mrr` | mean reciprocal rank of the answer-bearing passage |
| `cache_hit_rate` | share of questions answered from the cache |
| `cache_encodings` | total entries encoded across the whole run |
| `cache_entries` | how many entries the cache holds |
| `out_of_scope_refusal_rate` | share of out-of-scope questions the system refused |
| `p50_latency_ms` / `p95_latency_ms` | query latency |
| `failures` | questions whose answer did not match the expected value |

`cache_encodings` is the headline number of this architecture. It should equal
`cache_entries`: every entry was encoded exactly once, and every question below was answered
from that encoding. If it is larger, something is rebuilding the corpus, and you are running
plain RAG with extra bookkeeping.

The report is written to `variants/t11_cache_augmented/evals/report.md`. Every number in
it comes from an executed evaluation.

---

## Testing

```bash
make test           # pytest
make lint           # ruff
make typecheck      # mypy
make gate           # all three, then the evaluation
```

The captured output of a clean run is in `proof/gate.txt`. The suite covers the cache
lifecycle directly: the corpus is encoded once and reused, a query never touches the corpus
store, the cache serves the corpus as it was at build time until it is refreshed, a refresh
rebuilds only what changed, and a deleted document is dropped.

---

## Docker

```bash
cp deploy/.env.example deploy/.env
docker compose -f deploy/docker-compose.yml --profile t11 up --build
curl http://localhost:8011/health
```

---

## Known limits

- **The cache serves stale content until it is refreshed.** That is the defining trade-off of
  this architecture, not a bug. The template detects it by content hash; your deployment still
  has to decide when to refresh.
- The offline cached artifact is a term profile, not key and value tensors. See "what is real"
  above.
- The cache lives in memory. A cache you want to survive a restart needs a disk or Redis
  backend, which is a different implementation of the same interface.
- `cache_encodings` counts entries encoded, not full corpus builds, so it reads the
  same whether the corpus was built once or refreshed in pieces. It does not measure the
  wall-clock saving against query-time retrieval, because the offline model has no encoder to
  save.

---

## License

MIT - see [LICENSE](LICENSE). Use it in client projects, modify it freely.

---

## Other templates

| # | Template | What it adds |
|---|---|---|
| [01](../01-naive-rag) | Naive RAG | The baseline this one builds on |
| [02](../02-advanced-rag) | Advanced RAG | Hybrid retrieval and reranking |
| [03](../03-modular-rag) | Modular RAG | Five swappable pipeline stages |
| [04](../04-long-context-rag) | Long-Context RAG | Whole documents in the prompt |
| [05](../05-cache-augmented-generation) | Cache-Augmented Generation | The corpus encoded once, reused |
| [16](../16-agentic-rag) | Agentic RAG | The router / grade / rewrite loop |
| [36](../36-multimodal-rag) | Multimodal RAG | Tables, scans and layout-aware retrieval |
| [39](../39-structured-rag) | Structured RAG | Text-to-SQL with write blocking |
| [40](../40-memory-conversational-rag) | Memory / Conversational RAG | Sessions, rewriting, handoff |
| [48](../48-verifiable-citation-rag) | Verifiable RAG | Per-claim verification and audit |
| [49](../49-privacy-preserving-rag) | Privacy-Preserving RAG | Multi-tenant isolation and RBAC |
