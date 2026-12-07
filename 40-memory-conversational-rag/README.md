# 40 Memory / Conversational RAG

**An assistant that remembers the conversation instead of restarting every turn.**

Session state is kept across turns, follow-up questions are rewritten so they stand alone, and the assistant knows when to stop and hand over to a human.

Template **40 of 52** in the
[RAG Architecture Templates](https://github.com/vibe-coder-swaroop/rag-architecture-templates)
collection. One folder per RAG architecture, each independently deployable and sellable.

---

## What this template does

- Tiered memory: working turns, running summaries and long-term session state
- Follow-up query rewriting, so a follow-up question resolves against the last subject
- Handoff detection that hands the conversation to a human instead of guessing
- Per-session rate limiting so one client cannot exhaust the budget
- Session TTL and expiry
- A signed WhatsApp webhook, so messages are only accepted from a verified sender

---

## Architecture

Every template in this collection is built on the same shared engine, so moving from one to
another is muscle memory. The engine is vendored into this folder, so it runs standalone.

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
variants/t3_conversational/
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

## Quick start

```bash
git clone https://github.com/vibe-coder-swaroop/rag-architecture-templates
cd rag-architecture-templates/40-memory-conversational-rag

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make bootstrap      # installs, generates the synthetic corpus
```

The **fake** preset is the default: a deterministic in-process LLM, embedder, reranker and NLI
model. Everything runs offline with no API key, no Docker and no external services.

```bash
make test           # pytest
make eval           # run the evaluation set for this variant
make run            # serve on port 8003
```

### With real models

```bash
export MODEL_PRESET=hosted
export OPENAI_API_KEY=sk-...
make eval
```

`MODEL_PRESET=local` uses Ollama and sentence-transformers. The interface is identical, so
no code changes are needed.

### With a real vector store

```bash
export RAG_STORE=qdrant
export QDRANT_URL=http://localhost:6333
docker compose -f deploy/docker-compose.yml --profile t3 up -d qdrant
```

`memory` is the default and needs nothing. `chroma` persists to disk without a server.

---

## HTTP API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe and index size |
| `POST` | `/ingest` | Index a path |
| `POST` | `/chat` | Ask a question in a session |
| `POST` | `/webhook/whatsapp` | Signed inbound WhatsApp message |

Interactive docs at `http://localhost:8003/docs`.

```bash
curl -X POST http://localhost:8003/ingest   -H 'content-type: application/json'   -d '{"path": "data/generated/northwind/docs"}'

curl -X POST http://localhost:8003/chat   -H 'content-type: application/json'   -d '{"query": "What is the price of NF-4471-B?"}'
```

---

## Configuration

Everything is set in `variants/t3_conversational/config.yaml`. Nothing is hardcoded.

```yaml
variant: t3
title: Memory / Conversational RAG
docs_path: data/generated/northwind/docs
eval_set: evals/t3.jsonl
retrieval:
  store: memory          # memory | chroma | qdrant
  mode: dense            # dense | hybrid
  k_retrieve: 30
  k_final: 5
  min_score: 0.08
  rerank: true
```

Environment variables in `deploy/.env.example` cover the model preset, provider keys and
service URLs.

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
| `out_of_scope_refusal_rate` | share of out-of-scope questions the system refused |
| `p50_latency_ms` / `p95_latency_ms` | query latency |
| `failures` | questions whose answer did not match the expected value |

The report is written to `variants/t3_conversational/evals/report.md`. Every number in it comes from an
executed evaluation.

A metric with no labelled questions reports `null`, not `0.0`. A retrieval metric on a
database-backed variant is `null` too, because there is no corpus retrieval to measure.

---

## Testing

```bash
make test           # pytest
make lint           # ruff
make typecheck      # mypy
make gate           # all three, then the evaluation
```

The captured output of a clean run is in `proof/gate.txt`.

---

## Docker

```bash
cp deploy/.env.example deploy/.env
docker compose -f deploy/docker-compose.yml --profile t3 up --build
curl http://localhost:8003/health
```

---

## Known limits

- The fake preset rewrites pronouns using a regex over the previous turns. A hosted model does this better.
- Memory that survives a restart needs the Redis backend; the in-process store is lost when the app exits.

---

## License

MIT - see [LICENSE](LICENSE). Use it in client projects, modify it freely.

---

## Other templates

| # | Template | What it adds |
|---|---|---|
| [01](../01-naive-rag) | Naive RAG | The baseline this one builds on |
| [02](../02-advanced-rag) | Advanced RAG | Hybrid retrieval and reranking |
| [16](../16-agentic-rag) | Agentic RAG | The router / grade / rewrite loop |
| [36](../36-multimodal-rag) | Multimodal RAG | Tables, scans and layout-aware retrieval |
| [39](../39-structured-rag) | Structured RAG | Text-to-SQL with write blocking |
| [40](../40-memory-conversational-rag) | Memory / Conversational RAG | Sessions, rewriting, handoff |
| [48](../48-verifiable-citation-rag) | Verifiable RAG | Per-claim verification and audit |
| [49](../49-privacy-preserving-rag) | Privacy-Preserving RAG | Multi-tenant isolation and RBAC |
