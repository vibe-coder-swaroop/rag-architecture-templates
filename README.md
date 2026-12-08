# RAG Architecture Templates

**52 RAG architectures. One self-contained, sellable template each.**

Every folder is an independent, production-shaped project — not a snippet, not a pseudo-code
sketch. Each one has a real pipeline, a real HTTP API, a real evaluation set, tests that pass
from a clean clone, a Dockerfile, and documentation you can hand to a client.

Built as a starting point for client work: pick the architecture that matches the problem, copy
the folder into your project, swap the providers, restyle it, ship it.

---

## Status

11 of 52 templates are built and verified. The rest are listed below with their place in the
build order.

| # | Template | Architecture | Gate |
|---|---|---|---|
| [01](./01-naive-rag) | **Naive RAG** | Baseline retrieve-and-generate | 17 tests, 0 eval failures |
| [02](./02-advanced-rag) | **Advanced RAG** | Hybrid BM25 + dense, cross-encoder reranking | 17 tests, 0 eval failures |
| [03](./03-modular-rag) | **Modular RAG** | Five independently swappable pipeline stages | 44 tests, 0 eval failures |
| [04](./04-long-context-rag) | **Long-Context RAG** | Whole documents in the prompt, no top-k hop | 33 tests, 0 eval failures |
| [05](./05-cache-augmented-generation) | **Cache-Augmented Generation** | Corpus encoded once at index time, reused by every query | 35 tests, 0 eval failures |
| [16](./16-agentic-rag) | **Agentic RAG** | Router → retrieve → grade → rewrite → generate | 17 tests, 0 eval failures |
| [36](./36-multimodal-rag) | **Multimodal RAG** | Document triage: prose, tables, scans | 17 tests, 0 eval failures |
| [39](./39-structured-rag) | **Structured RAG** | Text-to-SQL with write blocking | 23 tests, 0 eval failures |
| [40](./40-memory-conversational-rag) | **Memory / Conversational RAG** | Sessions, rewriting, human handoff | 19 tests, 0 eval failures |
| [48](./48-verifiable-citation-rag) | **Verifiable RAG** | Per-claim entailment and audit trail | 17 tests, 0 eval failures |
| [49](./49-privacy-preserving-rag) | **Privacy-Preserving RAG** | Multi-tenant isolation, JWT, RBAC | 19 tests, 0 eval failures |

Every template above passes, from a clean virtualenv:

- `ruff check core variants tests data` — no findings
- `mypy core variants` — no issues
- `pytest -q` — all tests pass
- `python -m core.evals.runner --variant ` — zero failed questions

The captured output of each run is in that template's `proof/gate.txt`.

Folder numbers follow the architecture taxonomy. The variant directory and the evaluation file
keep their own internal id, so they do not always match:

| Folder | Variant directory | Evaluation set | Port |
|---|---|---|---|
| `01-naive-rag` | `variants/t1_starter` | `evals/t1.jsonl` | 8001 |
| `02-advanced-rag` | `variants/t2_advanced` | `evals/t2.jsonl` | 8002 |
| `03-modular-rag` | `variants/t9_modular` | `evals/t9.jsonl` | 8009 |
| `04-long-context-rag` | `variants/t10_long_context` | `evals/t10.jsonl` | 8010 |
| `05-cache-augmented-generation` | `variants/t11_cache_augmented` | `evals/t11.jsonl` | 8011 |
| `16-agentic-rag` | `variants/t6_agentic` | `evals/t6.jsonl` | 8006 |
| `36-multimodal-rag` | `variants/t5_document_heavy` | `evals/t5.jsonl` | 8005 |
| `39-structured-rag` | `variants/t4_text_to_sql` | `evals/t4.jsonl` | 8004 |
| `40-memory-conversational-rag` | `variants/t3_conversational` | `evals/t3.jsonl` | 8003 |
| `48-verifiable-citation-rag` | `variants/t7_verifiable` | `evals/t7.jsonl` | 8007 |
| `49-privacy-preserving-rag` | `variants/t8_multitenant` | `evals/t8.jsonl` | 8008 |

---

## The full list

Numbered by the order worth building them in, not by novelty. Start at 01 and work up — each
one assumes you understand the one before it.

### Core pipeline

| # | Template | What it does | Status |
|---|---|---|---|
| [01](./01-naive-rag) | Naive RAG | Chunk, embed, store, retrieve, generate | ✅ Ready |
| [02](./02-advanced-rag) | Advanced RAG | + hybrid BM25/dense retrieval, cross-encoder reranking | ✅ Ready |
| [03](./03-modular-rag) | Modular RAG | Five independently swappable pipeline stages | ✅ Ready |
| [04](./04-long-context-rag) | Long-Context RAG | Whole documents in context, no retrieval hop | ✅ Ready |
| [05](./05-cache-augmented-generation) | Cache-Augmented Generation | Precomputed KV cache for the whole corpus | ✅ Ready |

### Adaptive and corrective

| # | Template | What it does | Status |
|---|---|---|---|
| 06 | Adaptive RAG | Routes each query by complexity | Planned |
| 07 | Corrective RAG (CRAG) | Evaluates evidence quality, falls back to web search | Planned |
| 08 | Self-RAG | Trained reflection tokens | Planned |
| 09 | Speculative RAG | Cheap drafter, expensive verifier | Planned |
| 10 | FLARE | Retrieves mid-generation on low confidence | Planned |
| 11 | Auto-RAG / DeepRAG | Retrieve-vs-reason decision at every step | Planned |
| 12 | Astute RAG | Reconciles parametric knowledge with retrieved text | Planned |
| 13 | CoRAG | Trained retrieval chains, tunable length | Planned |
| 14 | RQ-RAG | Fine-tuned query rewriting via special tokens | Planned |
| 15 | REFRAG | RL policy expands compressed chunks on demand | Planned |

### Agentic and research

| # | Template | What it does | Status |
|---|---|---|---|
| [16](./16-agentic-rag) | Agentic RAG | LLM drives retrieval and tool calls in a loop | ✅ Ready |
| 17 | Agentic Web RAG | Live web search as the retrieval backend | Planned |
| 18 | Deep Research RAG | Parallel agents, long-form cited report | Planned |
| 19 | Tree of Thought RAG | Competing branches, scored and pruned | Planned |

### Graph and hierarchical

| # | Template | What it does | Status |
|---|---|---|---|
| 20 | Graph RAG | Knowledge graph + community summaries | Planned |
| 21 | LightRAG | Dual-level entity and theme retrieval, incremental updates | Planned |
| 22 | HippoRAG | Personalised PageRank over an LLM-built graph | Planned |
| 23 | KAG | Logical-form reasoning with mutual KG/text indexing | Planned |
| 24 | GraphReader / GNN-RAG | Graph-of-notes traversal / GNN reasoning subgraphs | Planned |
| 25 | LazyGraphRAG | Cheap index-time graph, query-time summaries | Planned |
| 26 | RAPTOR | Recursive clustering into a summary tree | Planned |

### Iterative and multi-hop

| # | Template | What it does | Status |
|---|---|---|---|
| 27 | Iterative / Multi-hop RAG | Retrieve, reason, retrieve until a stopping condition | Planned |
| 28 | LongRAG + Self-Route | Large grouped units, per-query routing | Planned |
| 29 | MemoRAG | Corpus memory generates query-time retrieval clues | Planned |

### Retrieval technique

| # | Template | What it does | Status |
|---|---|---|---|
| 30 | HyDE | Embed a hypothetical answer instead of the query | Planned |
| 31 | RAG-Fusion | N query reformulations, N retrievals, RRF merge | Planned |
| 32 | Contextual RAG | LLM prepends document context to each chunk | Planned |
| 33 | ColRAG / ColBERT | Late interaction, one vector per token | Planned |
| 34 | DPR | Contrastively trained bi-encoder retrieval | Planned |
| 35 | Few-Shot Example RAG | Retrieve demonstration pairs instead of documents | Planned |

### Modality and structure

| # | Template | What it does | Status |
|---|---|---|---|
| [36](./36-multimodal-rag) | Multimodal RAG | Images, video, audio and pages as first-class evidence | ✅ Ready |
| 37 | VisRAG | VLM reads pages as images, no OCR | Planned |
| 38 | Table-Aware RAG | Row-level chunking with column headers | Planned |
| [39](./39-structured-rag) | Structured RAG | Text-to-SQL with schema linking | ✅ Ready |

### Memory and conversation

| # | Template | What it does | Status |
|---|---|---|---|
| [40](./40-memory-conversational-rag) | Memory / Conversational RAG | Tiered memory, history-aware query rewriting | ✅ Ready |

### Training-time

| # | Template | What it does | Status |
|---|---|---|---|
| 41 | REALM | End-to-end learned retrieval | Planned |
| 42 | RETRO | Chunked cross-attention over a trillion-token store | Planned |
| 43 | Atlas | Jointly trained Contriever + Fusion-in-Decoder | Planned |
| 44 | Fusion-in-Decoder | Encode passages separately, fuse in the decoder | Planned |
| 45 | RAFT | Fine-tunes the generator on oracle documents | Planned |
| 46 | Search-R1 / Reasoning RAG | RL-trained interleaved think/search tokens | Planned |
| 47 | WebGPT / Tool-Augmented LM | Learned browser actions via RLHF | Planned |

### Operational and compliance

| # | Template | What it does | Status |
|---|---|---|---|
| [48](./48-verifiable-citation-rag) | Verifiable / Citation RAG | Per-claim NLI attribution verification | ✅ Ready |
| [49](./49-privacy-preserving-rag) | Privacy-Preserving RAG | On-device embedding, DP noise, federated retrieval | ✅ Ready |
| 50 | Streaming / Real-Time RAG | Event stream to index in seconds | Planned |
| 51 | SURGE | Schema-constrained generation with per-field grounding | Planned |
| 52 | Recursive Document Summarization RAG | Multi-level summary tree with query routing | Planned |

---

## What every template includes

```
NN-name/
  core/                  the shared engine, vendored so the folder stands alone
  variants/tN_*/        the variant's config.yaml and entry point
  tests/                engine tests plus this variant's own
  data/synthetic/       deterministic corpus generator
  evals/tN.jsonl        the evaluation set
  deploy/               Dockerfile, docker-compose.yml, .env.example
  proof/gate.txt        captured ruff / mypy / pytest output
  pyproject.toml        packaging, ruff and mypy config
  Makefile              bootstrap / test / lint / eval / run / gate
  README.md             setup, architecture, API reference, known limits
```

Every template is built to the same conventions, so moving from one to another is muscle memory:

- **Three interfaces to swap** — `ChatLLM`, `Embedder`, `VectorStore`
- **One config file** — `variants/tN/config.yaml` is the only thing that distinguishes a template
- **Offline by default** — a deterministic fake LLM, embedder, reranker and NLI model, so the
  whole thing runs with no API key, no Docker and no external services
- **Real evaluation** — recall, MRR, refusal rate and latency, measured from an executed run

### The shared engine

All eleven templates are built on the same engine, vendored into each folder so it runs
alone. Three of them add to it: template 03 adds `core/modular/`, because the modular pipeline
is the point of that template, template 04 adds `core/retrieval/long_context.py`, because the
whole-document strategy is the point of that one, and template 05 adds `core/cache/`, because
the corpus prefix cache is the point of that one:

```
core/
  config/         typed config, YAML loading, model presets
  adapters/       ChatLLM, Embedder, Reranker, Entailment + fake/openai/ollama/local impls
  store/          VectorStore interface + memory / chroma / qdrant / bm25
  ingest/         loaders, triage, chunker, contextual augmentation
  retrieval/      dense/sparse search, RRF fusion, reranking
                  long_context.py                 - whole-document packing (04 only)
  generation/     prompts, guardrails, generation
  memory/         session state, follow-up rewriting
  sql/            schema index, validation, execution, text-to-SQL agent
  agent/          the agent state machine and its budgets
  verify/         claim decomposition, entailment, audit trail
  tenancy/        JWT, RBAC, PII redaction, tenant lifecycle
  observability/  logging, cost accounting, traces
  evals/          metrics, runner, report
  api/            the FastAPI app factory
  text.py         shared tokenisation and the relevance threshold
  modular/        the modular layer - stage registry, pipeline and shipped modules (03 only)
  cache/          the corpus prefix cache - build, reuse, invalidate, stats (05 only)
```

---

## Using these for client work

These are starting points, not finished products. The intended workflow:

1. **Pick the architecture** the client's problem actually calls for
2. **Copy the folder** into your project
3. **Swap the providers** — their vector DB, their LLM, their auth
4. **Restyle** — wire the API into their existing stack
5. **Ship**

The README in each folder documents what to change and why.

---

## Design principles

**Offline first.** Every template runs end to end with no API key. That makes them demoable,
testable in CI, and honest about what is measured versus what is mocked.

**Measure retrieval and generation separately.** They fail independently, and you cannot fix
what you have not measured.

**Refuse rather than guess.** Out-of-scope questions must produce a refusal, not a confident
wrong answer. Every template has an out-of-scope refusal rate in its evaluation.

**Report undefined metrics as null.** A metric with no labelled questions reports `null`,
not `0.0`. A zero reads like a failure when nothing was measured.

**Escalate the paradigm last.** A well-built Advanced RAG system beats a naive Agentic one on
most workloads, at a fraction of the latency and cost.

---

## License

MIT — see [LICENSE](LICENSE). Use freely in client work, modify, resell.

---

## Acknowledgements

The engine and the eleven finished templates are built on patterns from the published literature
and mainstream open-source projects — LangChain, LlamaIndex, Haystack, Microsoft GraphRAG,
LightRAG, RAGFlow, DSPy, ColBERT, RAPTOR and others. The modular pipeline follows the
five-stage decomposition in *Modular RAG: Transforming RAG Systems into LEGO-like Reconfigurable
Frameworks* (Gao et al., 2024), and the index-time encoding in *Cache-Augmented
Generation* (Shi et al., 2024). Each template credits its origins in its
own README.
