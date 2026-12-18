# 06 Adaptive RAG

Routes each question by complexity: greetings skip retrieval, simple questions use one hybrid retrieval, and complex questions use bounded iterative evidence gathering.

The service is self-contained and offline-first. The selected implementation is `AdaptiveStrategy` in `core/architectures/adaptive.py`, configured by `variants/t12_adaptive/config.yaml`.

```text
question -> complexity router -> direct | simple | multi-step | complex
                                  |          |             |
                               answer    retrieve     bounded retrieval chain
                                             \             /
                                          cited generation
```

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python data/synthetic/generate.py
pytest -q
python -m core.evals.runner --variant t12
uvicorn variants.t12_adaptive.main:app --port 8012
```

`POST /chat` returns `details.route`, retrieval counts, citations, and execution steps. `GET /architecture` reports the selected strategy and index state. `POST /ingest` indexes documents and refreshes derived strategy state.

## Production boundary

The offline router is deterministic and based on query shape. Replace it with a learned complexity classifier when needed; keep the same strategy interface, refusal behavior, and retrieval budgets. The default fake models are for repeatable development, not production semantic quality.
