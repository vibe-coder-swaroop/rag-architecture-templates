# 04 Long-Context RAG

**Whole documents in the prompt, no top-k retrieval hop.**

Most RAG systems chop a corpus into chunks, embed them, rank them, and put five in the prompt.
This template does the opposite. A cheap lexical pass picks the *documents* that matter, and
then every chunk of those documents goes into the prompt, in reading order, up to a character
budget. Chunking survives only as a storage detail — the boundaries are re-assembled away
before the model sees them.

Template **04 of 52** in the
[RAG Architecture Templates](https://github.com/vibe-coder-swaroop/rag-architecture-templates)
collection. One folder per RAG architecture, each independently deployable and sellable.

---

## What this template does

- Document-level selection: one BM25 pass over the corpus, aggregated into a document ranking
- Every chunk of the selected documents packed into the prompt, in document order
- A configurable character budget, with truncation reported rather than hidden
- `POST /context` shows exactly what would be packed, before you pay for it
- An evaluation set whose answers sit in different parts of a long document
- A corpus with a genuinely long operations manual, so the architecture has something to prove

---

## Architecture

Same shared engine as every other template, vendored into this folder so it runs standalone.
This template adds one module to it: `core/retrieval/long_context.py`.

```
core/
  config/         schema.py, loader.py, presets.py  - typed config, YAML loading, model presets
  adapters/       base.py, registry.py, impl/        - ChatLLM, Embedder, Reranker, Entailment
  store/          base.py, memory_store.py,
                  chroma_store.py, qdrant_store.py, bm25.py
  ingest/         loaders.py, triage.py, chunker.py, contextual.py, pipeline.py
  retrieval/      pipeline.py, fusion.py             - dense/sparse search, RRF, reranking
                  long_context.py                    - THE LONG-CONTEXT STRATEGY
  generation/     prompts.py, guardrails.py, generate.py
  memory/         session.py, rewrite.py             - session state, follow-up rewriting
  sql/            schema_index.py, validate.py, execute.py, agent_sql.py
  agent/          graph.py, limits.py                - the agent state machine and its budgets
  verify/         claims.py, entail.py, audit.py     - claim decomposition, NLI, audit trail
  tenancy/        auth.py, rbac.py, pii.py, sync.py   - JWT, RBAC, redaction, tenant lifecycle
  observability/  logging.py, cost.py, traces.py
  evals/          metrics.py, runner.py, report.py   - recall, MRR, refusal rate, latency
  api/            app_factory.py, schemas.py, deps.py - the FastAPI app
variants/t10_long_context/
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

## How it works

```
question
  -> BM25 over the corpus                (one lexical pass, no embedding call)
  -> aggregate the hits into documents    (a document that matched twice outranks one that matched once)
  -> take the top N documents
  -> pack every chunk of those documents, in document order, up to the budget
  -> one model call with the whole thing
```

Three deliberate choices:

**The selection pass is lexical.** A single BM25 query is one index lookup, against the
embedding plus vector search that top-k retrieval needs. In this architecture the prompt is
the expensive part, so the retrieval should be cheap.

**The chunk size is deliberately small.** `chunking.size_tokens` is 250 here, not 800. The
chunk boundary is a storage detail, and the point of the test suite is that it does not leak
into the answer: the document is reassembled before the model ever sees it.

**The budget is reported, not hidden.** If the packed context overflows `max_chars`, the
response says `"truncated": true` rather than quietly dropping the tail.

---

## Quick start

```bash
git clone https://github.com/vibe-coder-swaroop/rag-architecture-templates
cd rag-architecture-templates/04-long-context-rag

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make bootstrap      # installs, generates the synthetic corpus
```

The **fake** preset is the default: a deterministic in-process LLM, embedder, reranker and NLI
model. Everything runs offline with no API key, no Docker and no external services.

```bash
make test           # pytest
make eval           # run the evaluation set for this variant
make run            # serve on port 8010
```

### With real models

```bash
export MODEL_PRESET=hosted
export OPENAI_API_KEY=sk-...
make eval
```

`MODEL_PRESET=local` uses Ollama and sentence-transformers. The interface is identical, so
no code changes are needed.

This architecture needs a model with a long context window. The default `fake` preset has
no window at all — it reads the whole prompt, which is fine for a test and useless for
production. Point `models.chat` at a long-context model before you ship this.

---

## HTTP API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe and index size |
| `POST` | `/context` | Show what would be packed into the prompt |
| `POST` | `/ingest` | Index a path |
| `POST` | `/chat` | Ask a question, get an answer with citations |

Interactive docs at `http://localhost:8010/docs`.

```bash
curl -X POST http://localhost:8010/ingest   -H 'content-type: application/json'   -d '{"path": "data/generated/northwind/docs"}'

curl -X POST http://localhost:8010/chat   -H 'content-type: application/json'   -d '{"query": "How many hours may a cold-chain shipment spend in transit?"}'

curl -X POST http://localhost:8010/context   -H 'content-type: application/json'   -d '{"query": "How many hours may a cold-chain shipment spend in transit?"}'
```

The `/chat` response reports the prompt it actually used:

```json
{
  "answer": "A cold-chain shipment may remain refrigerated for the entire journey, but must not exceed 48 hours in transit. [c2]",
  "refused": false,
  "citations": [{"marker": "c2", "file": ".../operations-manual.md", "page": 1, "chunk_id": "..."}],
  "documents": [
    {"doc_id": "...", "file": ".../operations-manual.md", "score": 8.21, "matched_chunks": 3}
  ],
  "context_chars": 11482,
  "context_tokens": 5218,
  "truncated": false,
  "stages": {"candidates": 12, "documents": 1, "packed": 6}
}
```

---

## Configuration

Everything is set in `variants/t10_long_context/config.yaml`. Nothing is hardcoded.

```yaml
variant: t10
title: Long-Context RAG
eval_set: evals/t10.jsonl
chunking:
  # Deliberately small: the chunk boundary is a storage detail here.
  size_tokens: 250
  overlap_tokens: 40
generation:
  context_max_chars: 60000
long_context:
  enabled: true
  max_documents: 3
  candidate_chunks: 30
  max_chars: 50000
  min_score: 0.0
```

`generation.context_max_chars` is the hard ceiling on what reaches the model;
`long_context.max_chars` is the budget the packer aims for. Keep the first at or above the
second, or the packer will fit text the generator then has to drop.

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
| `context_coverage` | share of questions whose answer-bearing passage reached the prompt |
| `recall_at_5` | *not applicable to this architecture* — reports null |
| `mrr` | *not applicable to this architecture* — reports null |
| `out_of_scope_refusal_rate` | share of out-of-scope questions the system refused |
| `p50_latency_ms` / `p95_latency_ms` | query latency |
| `failures` | questions whose answer did not match the expected value |

Long-context retrieval does not rank chunks, so recall at k and MRR have no meaning for it.
They report `null` rather than being filled in with a number that measures something else.
What it can report is `context_coverage`: whether the passage holding the answer made it
into the prompt at all. That is the honest metric for this architecture, and it is the one that
tells you whether the document selection worked.

The report is written to `variants/t10_long_context/evals/report.md`. Every number in it
comes from an executed evaluation.

---

## Testing

```bash
make test           # pytest
make lint           # ruff
make typecheck      # mypy
make gate           # all three, then the evaluation
```

The captured output of a clean run is in `proof/gate.txt`. The suite covers document
selection, the whole-document packing, the ordering of the packed context, the budget, the
refusal path, the HTTP surface and the evaluation set. One test asserts the architectural
claim directly: the chunk holding the answer is *not* in the top-5 lexical shortlist, and the
answer still comes back right.

---

## Docker

```bash
cp deploy/.env.example deploy/.env
docker compose -f deploy/docker-compose.yml --profile t10 up --build
curl http://localhost:8010/health
```

---

## Known limits

- The offline fake model has no context window, so it reads the whole prompt. It will not tell
  you what a real long-context model does with 50,000 characters.
- Lexical selection misses a document that answers the question in different words. A dense
  first pass would catch more paraphrases, at the cost of an embedding call per query.
- The packer stops at the first chunk that does not fit. On a long document that can cut the
  tail off mid-section, which is why `truncated` is reported rather than assumed away.
- This template's corpus contains a long operations manual that the other templates do not
  have. It exists so the architecture has something to demonstrate.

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
| [16](../16-agentic-rag) | Agentic RAG | The router / grade / rewrite loop |
| [36](../36-multimodal-rag) | Multimodal RAG | Tables, scans and layout-aware retrieval |
| [39](../39-structured-rag) | Structured RAG | Text-to-SQL with write blocking |
| [40](../40-memory-conversational-rag) | Memory / Conversational RAG | Sessions, rewriting, handoff |
| [48](../48-verifiable-citation-rag) | Verifiable RAG | Per-claim verification and audit |
| [49](../49-privacy-preserving-rag) | Privacy-Preserving RAG | Multi-tenant isolation and RBAC |
