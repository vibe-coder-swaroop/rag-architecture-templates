# 52 Recursive Document Summarization RAG

Route across corpus, document, and section summaries.

This is a self-contained, offline-first RAG service. It vendors the shared engine and implements the architecture in `core/architectures/`, with a typed strategy selected by `variants/t52_recursive_summary/config.yaml`.

## Execution path

```text
question -> recursive_summary strategy -> evidence retrieval -> guarded cited generation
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
python -m core.evals.runner --variant t52
uvicorn variants.t52_recursive_summary.main:app --port 8052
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
python -m core.evals.runner --variant t52
```

The checked-in evaluation contains answer-bearing and out-of-scope questions. The generated report is at `variants/t52_recursive_summary/evals/report.md`.

## Production boundary

The default deterministic adapters are for repeatable development and evaluation. Swap in production models for learned semantic quality.

Use the existing `ChatLLM`, `Embedder`, and `VectorStore` interfaces to connect hosted/local models and persistent stores. Dockerfile and Compose configuration are in `deploy/`.
