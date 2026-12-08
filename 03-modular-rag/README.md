# 03 Modular RAG

**Five pipeline stages you can swap like Lego bricks.**

A RAG system is usually a single long function: retrieve, then generate, and hope nobody needs
the retrieval changed. This template splits the pipeline into five stages — routing, retrieval,
reasoning, generation and post-processing — where each stage is a named module behind a
register. Swapping one means changing one line of configuration. The other four do not know it
happened.

Template **03 of 52** in the
[RAG Architecture Templates](https://github.com/vibe-coder-swaroop/rag-architecture-templates)
collection. One folder per RAG architecture, each independently deployable and sellable.

---

## What this template does

- Five stages, fifteen shipped modules, one registry
- The assembly lives in `variants/t9_modular/config.yaml`, not in code
- Named profiles (`fast`, `balanced`, `accurate`) selectable per request
- `GET /modules` lists every module that can be selected by name
- Every response carries the module trace, so you can see which pipeline answered it
- Writing a new module is one class and one decorator

---

## Architecture

Same shared engine as every other template, vendored into this folder so it runs standalone.
This template adds one package to it: `core/modular/`.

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
  text.py         shared tokenisation and the relevance threshold
  modular/        THE MODULAR LAYER - this template's addition
    base.py       ModuleContext, ModuleDeps, the Stage base class
    registry.py   the module registry and the STAGES tuple
    pipeline.py   ModularPipeline - assemble the stages and run them
    stages/       the shipped modules, one file per stage
variants/t9_modular/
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

## The five stages

```
routing  ->  retrieval  ->  reasoning  ->  generation  ->  postprocess
```

| Stage | Shipped modules | What it decides |
|---|---|---|
| `routing` | `always`, `keyword`, `llm` | Whether to retrieve at all, and how |
| `retrieval` | `dense`, `hybrid`, `hybrid_rerank` | Which passages are evidence |
| `reasoning` | `direct`, `decompose`, `filter` | What to do with the evidence |
| `generation` | `cited`, `concise`, `structured` | How the answer is written |
| `postprocess` | `citations`, `guardrail`, `verify` | Whether the answer is trustworthy |

Each stage receives one `ModuleContext` and returns it. That is the whole contract, which is
why a stage can be replaced without touching its neighbours.

The literature calls the last stage the *citation* module. Here it also carries the two checks
that belong after generation: claim verification and the question-coverage guardrail.

### Profiles

Three assemblies ship in the config. A client picks one per request with `"profile"`:

| Profile | routing | retrieval | reasoning | generation | postprocess |
|---|---|---|---|---|---|
| `fast` | keyword | dense | direct | concise | citations |
| `balanced` | keyword | hybrid | direct | cited | citations |
| `accurate` | llm | hybrid_rerank | decompose | cited | verify |

---

## Writing your own module

One class, one decorator, and the module is selectable by name:

```python
# core/modular/stages/reasoning.py
from ..base import ModuleContext, ModuleDeps, Stage
from ..registry import register


@register("reasoning", "rerank_in_context", "Re-rank the evidence inside the prompt.")
class ContextReranker(Stage):
    """Reorder the retrieved passages before the answer is written."""

    def run(self, ctx: ModuleContext, deps: ModuleDeps) -> ModuleContext:
        ctx.retrieval.hits.sort(key=lambda hit: -hit.score)
        return ctx
```

It is now selectable:

```yaml
modular:
  assembly:
    reasoning: rerank_in_context
```

The registry rejects unknown stage names at import time, and the pipeline refuses to assemble
without a module for every stage. A typo fails at start-up, not on the first question.

---

## Quick start

```bash
git clone https://github.com/vibe-coder-swaroop/rag-architecture-templates
cd rag-architecture-templates/03-modular-rag

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make bootstrap      # installs, generates the synthetic corpus
```

The **fake** preset is the default: a deterministic in-process LLM, embedder, reranker and NLI
model. Everything runs offline with no API key, no Docker and no external services.

```bash
make test           # pytest
make eval           # run the evaluation set for this variant
make run            # serve on port 8009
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
| `GET` | `/modules` | Every module that can be selected by name |
| `GET` | `/profiles` | The named assemblies this deployment serves |
| `POST` | `/ingest` | Index a path |
| `POST` | `/chat` | Ask a question, get an answer with citations |
| `POST` | `/chat` with `"profile"` | Ask a question through a named assembly |

Interactive docs at `http://localhost:8009/docs`.

```bash
curl -X POST http://localhost:8009/ingest   -H 'content-type: application/json'   -d '{"path": "data/generated/northwind/docs"}'

curl -X POST http://localhost:8009/chat   -H 'content-type: application/json'   -d '{"query": "What is the price of NF-4471-B?"}'

curl -X POST http://localhost:8009/chat   -H 'content-type: application/json'   -d '{"query": "What is the price of NF-4471-B?", "profile": "accurate"}'
```

Every `/chat` response carries the module trace, so you can see which pipeline produced it:

```json
{
  "answer": "NF-4471-B is a stainless steel pressure valve rated to 16 bar. [c2]",
  "refused": false,
  "route": "retrieve",
  "modules": [
    {"stage": "routing", "module": "keyword", "ms": 0.02},
    {"stage": "retrieval", "module": "hybrid", "ms": 0.41},
    {"stage": "reasoning", "module": "direct", "ms": 0.01},
    {"stage": "generation", "module": "cited", "ms": 0.63},
    {"stage": "postprocess", "module": "citations", "ms": 0.01}
  ]
}
```

---

## Configuration

Everything is set in `variants/t9_modular/config.yaml`. Nothing is hardcoded.

```yaml
variant: t9
title: Modular RAG
eval_set: evals/t9.jsonl
modular:
  enabled: true
  assembly:                 # the pipeline used by default
    routing: keyword
    retrieval: hybrid
    reasoning: direct
    generation: cited
    postprocess: citations
  params:                   # per-stage options
    retrieval:
      k_retrieve: 30
      k_final: 5
      min_score: 0.08
    postprocess:
      threshold: 0.34
  profiles:                 # named assemblies, selectable per request
    fast:
      routing: keyword
      retrieval: dense
      reasoning: direct
      generation: concise
      postprocess: citations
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

The report is written to `variants/t9_modular/evals/report.md`. Every number in it comes from
an executed evaluation.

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

The captured output of a clean run is in `proof/gate.txt`. The suite covers the registry,
the pipeline assembly, every shipped module, the HTTP surface and the evaluation set.

---

## Docker

```bash
cp deploy/.env.example deploy/.env
docker compose -f deploy/docker-compose.yml --profile t9 up --build
curl http://localhost:8009/health
```

---

## Known limits

- The offline models are rule-driven, not learned. The `llm` router and the `decompose`
  reasoner are deliberately simple so the template runs with no API key.
- The coverage guardrail never fires with the offline generator, because that generator already
  refuses ungrounded answers. It earns its keep with a real model, which will sometimes answer
  from evidence that does not cover the question.
- `hybrid_rerank` costs one model call per candidate. The reranker is only built when
  `models.reranker` is set in the config.
- Recall is measured against passages derived from the expected answer at eval time. It measures
  whether the answer-bearing passage surfaced, not whether a human would call the answer good.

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
| [16](../16-agentic-rag) | Agentic RAG | The router / grade / rewrite loop |
| [36](../36-multimodal-rag) | Multimodal RAG | Tables, scans and layout-aware retrieval |
| [39](../39-structured-rag) | Structured RAG | Text-to-SQL with write blocking |
| [40](../40-memory-conversational-rag) | Memory / Conversational RAG | Sessions, rewriting, handoff |
| [48](../48-verifiable-citation-rag) | Verifiable RAG | Per-claim verification and audit |
| [49](../49-privacy-preserving-rag) | Privacy-Preserving RAG | Multi-tenant isolation and RBAC |
