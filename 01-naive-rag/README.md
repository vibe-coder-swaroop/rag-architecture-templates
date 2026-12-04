# Naive RAG

**The baseline retrieval-augmented generation pipeline, built to be extended.**

Chunk, embed, store, retrieve, prompt, generate. Every stage sits behind a small
interface, so you can swap the vector database, the embedding model or the LLM
without touching the pipeline.

This is template **01 of 52** in the
[RAG Architecture Templates](https://github.com/vibe-coder-swaroop/rag-architecture-templates)
collection - one folder per RAG architecture, each independently deployable.

---

## Why this is the one to start from

Naive RAG is the reference architecture every other variant in this collection
builds on. It is deliberately unglamorous:

| Decision | Default | Why |
|---|---|---|
| Chunking | Recursive, ~500 tokens, 15% overlap | 2026 benchmarks favour boring recursive splitting over semantic chunking (69% vs 54% accuracy) |
| Retrieval | Dense vector, top-k | The floor every other architecture improves on |
| Generation | Cite-only prompt | Teaches the model to refuse rather than hallucinate |
| Answer format | Numbered citations | Every claim traceable to a source passage |

The upgrade path is short and well understood: add hybrid search, add a
reranker, add a feedback loop. That is template 02.

---

## Architecture

```
INDEXING (once, or whenever documents change)
  loaders.py    PDF / DOCX / HTML / MD / TXT  ->  Document
  chunking.py   Document                     ->  Chunk
  embeddings.py Chunk                        ->  vector
  vectorstore.py vector                      ->  persisted

QUERYING (every request)
  embeddings.py question                     ->  vector
  vectorstore.py vector                      ->  top-k SearchHit
  generation.py SearchHit + question         ->  grounded answer + citations
```

```
        +-----------+      +-----------+      +------------+
        |  Document | ---> |   Chunk   | ---> |  Embedding |
        +-----------+      +-----------+      +------------+
                                                    |
                                                    v
                                            +------------+
                                            | Vector Store|
                                            +------------+
                                                    |
                        question  ------------->|
                                                    v
       +----------+      +----------+      +-------------+
       | Question | ---> | Retrieval | ---> |   Prompt    |
       +----------+      +----------+      +-------------+
                                                    |
                                                    v
                                            +-------------+
                                            |   Answer   |
                                            | + Citations|
                                            +-------------+
```

---

## Quick start

```bash
git clone https://github.com/vibe-coder-swaroop/rag-architecture-templates
cd rag-architecture-templates/01-naive-rag

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then add your API key

# 1. Index your documents
python -m naive_rag ingest ./data/sample-docs

# 2. Ask a question
python -m naive_rag query "How long do I have to request a refund?"

# 3. Or run the API
python -m naive_rag serve
```

### Try it with zero API keys

The offline stack (deterministic hash embeddings + extractive generator) runs
the entire pipeline with no network and no key. Useful for demos, CI and
evaluating the plumbing before you pay for tokens.

```bash
RAG_OFFLINE=true python -m naive_rag ingest ./data/sample-docs --reset
RAG_OFFLINE=true python -m naive_rag query "What is the shipping cost?"
```

---

## HTTP API

```bash
python -m naive_rag serve      # http://localhost:8000
```

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Liveness probe |
| GET | `/status` | Config and index size |
| POST | `/ingest` | Index documents |
| POST | `/query` | Ask a question, get answer + citations |
| POST | `/query/stream` | Same, streamed as server-sent events |

Interactive docs at `http://localhost:8000/docs`.

```bash
curl -X POST http://localhost:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"paths": ["./data/sample-docs"]}'

curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "How long do I have to request a refund?"}'
```

Response shape:

```json
{
  "question": "How long do I have to request a refund?",
  "answer": "Refunds are available within 30 days of purchase [1]. To request a refund, contact the support team with your order number [1].",
  "citations": [
    {
      "index": 1,
      "source": "data/sample-docs/support-policy.md",
      "snippet": "Refunds are available within 30 days of purchase...",
      "score": 0.7321
    }
  ],
  "model": "gpt-4o-mini",
  "timings_ms": {"embed_ms": 41.2, "retrieve_ms": 12.8, "generate_ms": 614.0}
}
```

---

## Configuration

Every setting is an environment variable prefixed `RAG_`. Copy
`.env.example` to `.env` - everything is optional.

| Variable | Default | Purpose |
|---|---|---|
| `RAG_EMBEDDING_PROVIDER` | `openai` | `openai` | `ollama` | `hash` |
| `RAG_EMBEDDING_MODEL` | `text-embedding-3-small` | Must match between index and query |
| `RAG_EMBEDDING_API_KEY` | - | Your provider key |
| `RAG_LLM_PROVIDER` | `openai` | `openai` | `ollama` | `echo` |
| `RAG_LLM_MODEL` | `gpt-4o-mini` | Generation model |
| `RAG_LLM_API_KEY` | - | Your provider key |
| `RAG_CHUNK_SIZE` | `2000` | Characters per chunk (~500 tokens) |
| `RAG_CHUNK_OVERLAP` | `300` | Overlap characters |
| `RAG_TOP_K` | `4` | Chunks passed to the model |
| `RAG_MIN_SCORE` | `0` | Drop hits below this cosine score |
| `RAG_VECTOR_STORE` | `chroma` | `chroma` | `memory` |
| `RAG_CHROMA_PERSIST_DIR` | `./data/chroma` | On-disk index location |
| `RAG_OFFLINE` | `false` | Force the no-API-key stack |

### Using Ollama instead (fully local)

```bash
RAG_EMBEDDING_PROVIDER=ollama \
RAG_EMBEDDING_MODEL=nomic-embed-text \
RAG_EMBEDDING_BASE_URL=http://localhost:11434 \
RAG_LLM_PROVIDER=ollama \
RAG_LLM_MODEL=llama3.2 \
RAG_LLM_BASE_URL=http://localhost:11434 \
python -m naive_rag ingest ./data/sample-docs
```

### Using any OpenAI-compatible endpoint

vLLM, LM Studio, Together, Groq and friends all work - point the base URLs at
them and keep the OpenAI providers.

```bash
RAG_EMBEDDING_BASE_URL=http://localhost:8000/v1 \
RAG_LLM_BASE_URL=http://localhost:8000/v1 \
RAG_EMBEDDING_API_KEY=dummy \
RAG_LLM_API_KEY=dummy \
python -m naive_rag ingest ./docs
```

---

## Project layout

```
01-naive-rag/
  src/naive_rag/
    config.py        Environment-driven settings
    schemas.py       Document / Chunk / SearchHit / Citation / RAGResponse
    loaders.py       File -> Document
    chunking.py      Recursive character splitter
    embeddings.py    Embedder protocol + OpenAI / Ollama / Hash
    vectorstore.py   VectorStore protocol + Chroma / Memory
    generation.py    Generator protocol + OpenAI / Ollama / Echo + prompts
    pipeline.py      Orchestration: ingest() and query()
    api.py           FastAPI app
    cli.py           Command line interface
  tests/             27 tests, no network required
  data/sample-docs/  Two sample documents to try it with
  Dockerfile
  docker-compose.yml
  Makefile
```

---

## Extending it

The whole design rests on three protocols. Implement one and swap it in.

**Swap the vector store** - implement `add`, `search`, `count`, `reset`:

```python
from naive_rag.vectorstore import VectorStore
from naive_rag.schemas import Chunk, SearchHit

class QdrantStore:
    def add(self, chunks, vectors): ...
    def search(self, query, top_k=4, min_score=0.0) -> list[SearchHit]: ...
    def count(self) -> int: ...
    def reset(self) -> None: ...
```

**Swap the embedder** - implement `embed_documents` and `embed_query`:

```python
from naive_rag.embeddings import Embedder

class MyEmbedder:
    model = "my-model"
    dimensions = 1024
    def embed_documents(self, texts): ...
    def embed_query(self, text): ...
```

**Swap the generator** - implement `generate`:

```python
from naive_rag.generation import Generator

class MyGenerator:
    model = "my-model"
    def generate(self, prompt: str) -> str: ...
```

Wire it up in `build_pipeline()` in `src/naive_rag/pipeline.py`.

### Where to go next

| If you want | Go to template |
|---|---|
| Hybrid search + reranking (the big win) | 02 Advanced RAG |
| Swappable stages, custom pipelines | 03 Modular RAG |
| Cross-document, relationship-aware retrieval | 20 Graph RAG |
| Self-critique and verification | 07 Corrective RAG, 08 Self-RAG |
| Multi-step reasoning | 16 Agentic RAG, 27 Multi-hop RAG |

---

## Testing

```bash
pip install -r requirements-dev.txt
pytest                    # 27 tests
ruff check src tests      # lint
mypy                      # type check
```

The suite runs entirely offline - no API keys, no network.

---

## Docker

```bash
docker compose up --build
curl -X POST http://localhost:8000/ingest \
  -H 'Content-Type: application/json' \
  -d '{"paths": ["/app/data/sample-docs"]}'
```

---

## Common gotchas

**Never mix embedding models.** Documents and queries must use the same model.
Mixing them silently destroys retrieval quality - no error, just bad answers.

**Re-index after changing the chunk size.** Old chunks keep their old
boundaries. Use `--reset` to clear the store first.

**Keep top-k small.** Four to eight chunks is the sweet spot. More context
means more noise and higher cost, not better answers.

**Deleting a source file does not remove its chunks.** The store is append-only.
Run `ingest --reset` to rebuild from scratch when sources change.

---

## License

MIT - see [LICENSE](LICENSE). Use it in client projects, modify it freely.

---

## Next in the collection

**[02 Advanced RAG](../02-advanced-rag)** - hybrid BM25 + dense retrieval with
a cross-encoder reranker. The single highest-ROI upgrade to this template.

**[03 Modular RAG](../03-modular-rag)** - the same pipeline split into five
independently swappable stages.
