# 27 Iterative / Multi-hop RAG

Retrieve repeatedly until evidence coverage or budget exhaustion.

This is a self-contained, offline-first RAG service. It vendors the shared engine and implements the architecture in `core/architectures/`, with a typed strategy selected by `variants/t32_iterative/config.yaml`.

## Execution path

```text
question -> iterative strategy -> evidence retrieval -> guarded cited generation
                        |
                        +-> /architecture execution/index metadata
```

The `/chat` response includes `architecture`, `steps`, and `details`, so routing and intermediate evidence decisions are observable. Out-of-scope questions use the same refusal path as the shared engine.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python data/synthetic/generate.py
pytest -q
python -m core.evals.runner --variant t32
uvicorn variants.t32_iterative.main:app --port 8032
```

No API key or external service is needed with the default fake providers.

## API

- `POST /ingest` indexes a document path and refreshes architecture-specific indexes.
- `POST /chat` returns a cited answer plus the strategy execution trace.
- `GET /architecture` reports the selected strategy and derived-index statistics.
- `GET /health` reports service and corpus health.

## Verification

```bash
ruff check core variants tests data
mypy core variants
pytest -q
python -m core.evals.runner --variant t32
```

The checked-in evaluation contains answer-bearing and out-of-scope questions. The generated report is at `variants/t32_iterative/evals/report.md`.

## Production boundary

The default deterministic adapters are for repeatable development and evaluation. Swap in production models for learned semantic quality.

Use the existing `ChatLLM`, `Embedder`, and `VectorStore` interfaces to connect hosted/local models and persistent stores. Dockerfile and Compose configuration are in `deploy/`.
