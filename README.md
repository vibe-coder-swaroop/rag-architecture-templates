# RAG Architecture Templates

**52 RAG architectures. 52 self-contained, production-shaped templates.**

Every folder is an independent, runnable project - not a snippet, not a
pseudo-code sketch. Each one has a real pipeline, a real HTTP API, a real CLI,
tests that pass, a Dockerfile, and documentation you can hand to a client.

Built as a starting point for client work: pick the architecture that matches
the problem, drop it into a project, restyle it, ship it.

---

## The collection

Each template is numbered by the order worth building them in, not by novelty.
Start at 01 and work up - each one assumes you understand the one before it.

### Core pipeline

| # | Template | What it does | Status |
|---|---|---|---|
| [01](./01-naive-rag) | **Naive RAG** | Chunk, embed, store, retrieve, generate | ✅ Ready |
| 02 | Advanced RAG | + hybrid BM25/dense retrieval, cross-encoder reranking | Planned |
| 03 | Modular RAG | Five independently swappable pipeline stages | Planned |
| 04 | Long-Context RAG | Whole documents in context, no retrieval hop | Planned |
| 05 | Cache-Augmented Generation | Precomputed KV cache for the whole corpus | Planned |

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
| 16 | Agentic RAG | LLM drives retrieval and tool calls in a loop | Planned |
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
| 36 | Multimodal RAG | Images, video, audio and pages as first-class evidence | Planned |
| 37 | VisRAG | VLM reads pages as images, no OCR | Planned |
| 38 | Table-Aware RAG | Row-level chunking with column headers | Planned |
| 39 | Structured RAG | Text-to-SQL with schema linking | Planned |

### Memory and conversation

| # | Template | What it does | Status |
|---|---|---|---|
| 40 | Memory / Conversational RAG | Tiered memory, history-aware query rewriting | Planned |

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
| 48 | Verifiable / Citation RAG | Per-claim NLI attribution verification | Planned |
| 49 | Privacy-Preserving RAG | On-device embedding, DP noise, federated retrieval | Planned |
| 50 | Streaming / Real-Time RAG | Event stream to index in seconds | Planned |
| 51 | SURGE | Schema-constrained generation with per-field grounding | Planned |
| 52 | Recursive Document Summarization RAG | Multi-level summary tree with query routing | Planned |

---

## What every template includes

```
<NN>-<name>/
  src/<package>/          Clean, layered, typed source
  tests/                  Tests that run offline, no API keys
  data/sample-docs/       Realistic sample documents
  README.md               Setup, architecture, API reference, extension guide
  .env.example            Every setting documented
  Dockerfile              Production container
  docker-compose.yml      One-command run
  Makefile                install / test / lint / serve
  pyproject.toml          Packaging, ruff and mypy config
```

Every template is built to the same conventions, so moving from one to another
is muscle memory:

- **Three protocols to swap** - embedder, vector store, generator
- **One pipeline object** - `ingest()` and `query()`
- **Config from the environment** - nothing hardcoded
- **Offline mode** - the whole thing runs with no API key
- **Citations on every answer** - traceable to a source passage

---

## Using these for client work

These are starting points, not finished products. The intended workflow:

1. **Pick the architecture** the client's problem actually calls for
2. **Copy the folder** into your project
3. **Swap the providers** - their vector DB, their LLM, their auth
4. **Restyle** - wire the API into their existing stack
5. **Ship**

The README in each folder documents what to change and why.

---

## Design principles

**Boring chunking wins.** 2026 benchmarks favour fixed-size recursive
splitting at ~500 tokens with 10-20% overlap (69% accuracy) over semantic
chunking (54%). Every template starts there and only deviates when the
architecture demands it.

**Hybrid search + reranking is the upgrade that matters.** It adds 10-30%
precision for 50-100ms. More architecture rarely beats it.

**Escalate the paradigm last.** A well-built Advanced RAG system beats a
naive Agentic one on most workloads, at a fraction of the latency and cost.

**Measure retrieval and generation separately.** They fail independently, and
you cannot fix what you have not measured.

---

## Status

Templates are built and verified one at a time, in order. Each is pushed only
after its test suite passes and its end-to-end flow has been exercised.

- [x] **01 Naive RAG** - 27 tests passing, CLI + API verified end to end
- [ ] 02 Advanced RAG
- [ ] 03 Modular RAG
- [ ] ...through 52

---

## License

MIT - see [LICENSE](LICENSE). Use freely in client work, modify, resell.

---

## Acknowledgements

Architectures and techniques are drawn from the published literature and
mainstream open-source projects - LangChain, LlamaIndex, Haystack, Microsoft
GraphRAG, LightRAG, RAGFlow, DSPy and others. Every template credits the
origins in its own README.
