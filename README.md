# RAG Architecture Templates

**52 RAG architectures. One self-contained, sellable template each.**

Every folder is an independent, production-shaped project — not a snippet, not a pseudo-code
sketch. Each one has a real pipeline, a real HTTP API, a real evaluation set, tests that pass
from a clean clone, a Dockerfile, and documentation you can hand to a client.

Built as a starting point for client work: pick the architecture that matches the problem, copy
the folder into your project, swap the providers, restyle it, ship it.

---

## Status

All 52 templates are built with standalone implementations, tests, evaluations, documentation, and
deployment files. Every architecture has an executable offline strategy and a documented production
boundary for research systems that normally require pretrained models or live external services.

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

| [06](./06-adaptive-rag) | **Adaptive RAG** | Routes each question by complexity: greetings skip retrieval, simple questions use one hybrid retrieval, and complex questions use bounded iterative evidence gathering. | 23 tests, 0 eval failures |
| [07](./07-corrective-rag) | **Corrective RAG (CRAG)** | Grade evidence, rewrite weak queries, and use a configured web fallback. | 21 tests, 0 eval failures |
| [08](./08-self-rag) | **Self-RAG** | Expose retrieval, relevance, and support reflection tokens. | 21 tests, 0 eval failures |
| [09](./09-speculative-rag) | **Speculative RAG** | Draft cheaply and verify citations against retrieved evidence. | 21 tests, 0 eval failures |
| [10](./10-flare) | **FLARE** | Trigger retrieval when initial generation confidence is low. | 21 tests, 0 eval failures |
| [11](./11-auto-rag-deeprag) | **Auto-RAG / DeepRAG** | Decide whether to retrieve or answer at every bounded step. | 21 tests, 0 eval failures |
| [12](./12-astute-rag) | **Astute RAG** | Reconcile corpus evidence with parametric knowledge safely. | 21 tests, 0 eval failures |
| [13](./13-corag) | **CoRAG** | Build tunable-length retrieval chains. | 21 tests, 0 eval failures |
| [14](./14-rq-rag) | **RQ-RAG** | Rewrite questions into atomic retrieval subqueries. | 21 tests, 0 eval failures |
| [15](./15-refrag) | **REFRAG** | Search compressed signatures and expand selected evidence. | 21 tests, 0 eval failures |
| [17](./17-agentic-web-rag) | **Agentic Web RAG** | Combine corpus retrieval with an explicit web provider. | 21 tests, 0 eval failures |
| [18](./18-deep-research-rag) | **Deep Research RAG** | Run parallel research branches and synthesize cited findings. | 21 tests, 0 eval failures |
| [19](./19-tree-of-thought-rag) | **Tree of Thought RAG** | Score retrieval branches and prune weaker evidence paths. | 21 tests, 0 eval failures |
| [20](./20-graph-rag) | **Graph RAG** | Expand vector hits through an entity/chunk graph. | 21 tests, 0 eval failures |
| [21](./21-lightrag) | **LightRAG** | Combine local entity and global theme retrieval. | 21 tests, 0 eval failures |
| [22](./22-hipporag) | **HippoRAG** | Propagate evidence scores with personalised PageRank. | 21 tests, 0 eval failures |
| [23](./23-kag) | **KAG** | Guide graph/text retrieval with a logical query form. | 21 tests, 0 eval failures |
| [24](./24-graphreader-gnn-rag) | **GraphReader / GNN-RAG** | Traverse a bounded graph-of-notes reasoning path. | 21 tests, 0 eval failures |
| [25](./25-lazygraphrag) | **LazyGraphRAG** | Build cheap graph links and summarize at query time. | 21 tests, 0 eval failures |
| [26](./26-raptor) | **RAPTOR** | Build and route a recursive summary tree. | 21 tests, 0 eval failures |
| [27](./27-iterative-multihop-rag) | **Iterative / Multi-hop RAG** | Retrieve repeatedly until evidence coverage or budget exhaustion. | 21 tests, 0 eval failures |
| [28](./28-longrag-self-route) | **LongRAG + Self-Route** | Route between grouped long units and ordinary chunks. | 21 tests, 0 eval failures |
| [29](./29-memorag) | **MemoRAG** | Derive retrieval clues from per-document memories. | 21 tests, 0 eval failures |
| [30](./30-hyde) | **HyDE** | Embed a hypothetical answer for retrieval. | 21 tests, 0 eval failures |
| [31](./31-rag-fusion) | **RAG-Fusion** | Fuse independent reformulation result lists with RRF. | 21 tests, 0 eval failures |
| [32](./32-contextual-rag) | **Contextual RAG** | Attach document and section context to selected chunks. | 21 tests, 0 eval failures |
| [33](./33-colrag-colbert) | **ColRAG / ColBERT** | Score token vectors using late-interaction MaxSim. | 21 tests, 0 eval failures |
| [34](./34-dpr) | **DPR** | Retrieve with separate query/document projections and lexical alignment. | 21 tests, 0 eval failures |
| [35](./35-few-shot-example-rag) | **Few-Shot Example RAG** | Retrieve demonstrations before generating from evidence. | 21 tests, 0 eval failures |
| [37](./37-visrag) | **VisRAG** | Use page-level visual representations without OCR. | 21 tests, 0 eval failures |
| [38](./38-table-aware-rag) | **Table-Aware RAG** | Retrieve table rows with their column headers. | 21 tests, 0 eval failures |
| [41](./41-realm) | **REALM** | Train query/document term weights for learned retrieval. | 21 tests, 0 eval failures |
| [42](./42-retro) | **RETRO** | Retrieve neighbours for each prompt segment. | 21 tests, 0 eval failures |
| [43](./43-atlas) | **Atlas** | Combine learned retrieval and passage-level decoder fusion. | 21 tests, 0 eval failures |
| [44](./44-fusion-in-decoder) | **Fusion-in-Decoder** | Encode passages separately before decoder fusion. | 21 tests, 0 eval failures |
| [45](./45-raft) | **RAFT** | Train oracle-document preference with distractors. | 21 tests, 0 eval failures |
| [46](./46-search-r1-reasoning-rag) | **Search-R1 / Reasoning RAG** | Interleave think and search steps in a bounded loop. | 21 tests, 0 eval failures |
| [47](./47-webgpt-tool-augmented-lm) | **WebGPT / Tool-Augmented LM** | Run constrained search/find/quote browser actions. | 21 tests, 0 eval failures |
| [50](./50-streaming-real-time-rag) | **Streaming / Real-Time RAG** | Apply idempotent events directly to the searchable index. | 22 tests, 0 eval failures |
| [51](./51-surge) | **SURGE** | Return schema-constrained output with per-fact grounding. | 21 tests, 0 eval failures |
| [52](./52-recursive-document-summarization-rag) | **Recursive Document Summarization RAG** | Route across corpus, document, and section summaries. | 21 tests, 0 eval failures |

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
| 06 | Adaptive RAG | Routes each query by complexity | ✅ Ready |
| 07 | Corrective RAG (CRAG) | Evaluates evidence quality, falls back to web search | ✅ Ready |
| 08 | Self-RAG | Trained reflection tokens | ✅ Ready |
| 09 | Speculative RAG | Cheap drafter, expensive verifier | ✅ Ready |
| [10](./10-flare) | FLARE | Retrieves mid-generation on low confidence | ✅ Ready |
| [11](./11-auto-rag-deeprag) | Auto-RAG / DeepRAG | Retrieve-vs-reason decision at every step | ✅ Ready |
| [12](./12-astute-rag) | Astute RAG | Reconciles parametric knowledge with retrieved text | ✅ Ready |
| [13](./13-corag) | CoRAG | Trained retrieval chains, tunable length | ✅ Ready |
| [14](./14-rq-rag) | RQ-RAG | Fine-tuned query rewriting via special tokens | ✅ Ready |
| [15](./15-refrag) | REFRAG | RL policy expands compressed chunks on demand | ✅ Ready |

### Agentic and research

| # | Template | What it does | Status |
|---|---|---|---|
| [16](./16-agentic-rag) | Agentic RAG | LLM drives retrieval and tool calls in a loop | ✅ Ready |
| [17](./17-agentic-web-rag) | Agentic Web RAG | Live web search as the retrieval backend | ✅ Ready |
| [18](./18-deep-research-rag) | Deep Research RAG | Parallel agents, long-form cited report | ✅ Ready |
| [19](./19-tree-of-thought-rag) | Tree of Thought RAG | Competing branches, scored and pruned | ✅ Ready |

### Graph and hierarchical

| # | Template | What it does | Status |
|---|---|---|---|
| [20](./20-graph-rag) | Graph RAG | Knowledge graph + community summaries | ✅ Ready |
| [21](./21-lightrag) | LightRAG | Dual-level entity and theme retrieval, incremental updates | ✅ Ready |
| [22](./22-hipporag) | HippoRAG | Personalised PageRank over an LLM-built graph | ✅ Ready |
| [23](./23-kag) | KAG | Logical-form reasoning with mutual KG/text indexing | ✅ Ready |
| [24](./24-graphreader-gnn-rag) | GraphReader / GNN-RAG | Graph-of-notes traversal / GNN reasoning subgraphs | ✅ Ready |
| [25](./25-lazygraphrag) | LazyGraphRAG | Cheap index-time graph, query-time summaries | ✅ Ready |
| [26](./26-raptor) | RAPTOR | Recursive clustering into a summary tree | ✅ Ready |

### Iterative and multi-hop

| # | Template | What it does | Status |
|---|---|---|---|
| [27](./27-iterative-multihop-rag) | Iterative / Multi-hop RAG | Retrieve, reason, retrieve until a stopping condition | ✅ Ready |
| [28](./28-longrag-self-route) | LongRAG + Self-Route | Large grouped units, per-query routing | ✅ Ready |
| [29](./29-memorag) | MemoRAG | Corpus memory generates query-time retrieval clues | ✅ Ready |

### Retrieval technique

| # | Template | What it does | Status |
|---|---|---|---|
| [30](./30-hyde) | HyDE | Embed a hypothetical answer instead of the query | ✅ Ready |
| [31](./31-rag-fusion) | RAG-Fusion | N query reformulations, N retrievals, RRF merge | ✅ Ready |
| [32](./32-contextual-rag) | Contextual RAG | LLM prepends document context to each chunk | ✅ Ready |
| [33](./33-colrag-colbert) | ColRAG / ColBERT | Late interaction, one vector per token | ✅ Ready |
| [34](./34-dpr) | DPR | Contrastively trained bi-encoder retrieval | ✅ Ready |
| [35](./35-few-shot-example-rag) | Few-Shot Example RAG | Retrieve demonstration pairs instead of documents | ✅ Ready |

### Modality and structure

| # | Template | What it does | Status |
|---|---|---|---|
| [36](./36-multimodal-rag) | Multimodal RAG | Images, video, audio and pages as first-class evidence | ✅ Ready |
| [37](./37-visrag) | VisRAG | VLM reads pages as images, no OCR | ✅ Ready |
| [38](./38-table-aware-rag) | Table-Aware RAG | Row-level chunking with column headers | ✅ Ready |
| [39](./39-structured-rag) | Structured RAG | Text-to-SQL with schema linking | ✅ Ready |

### Memory and conversation

| # | Template | What it does | Status |
|---|---|---|---|
| [40](./40-memory-conversational-rag) | Memory / Conversational RAG | Tiered memory, history-aware query rewriting | ✅ Ready |

### Training-time

| # | Template | What it does | Status |
|---|---|---|---|
| [41](./41-realm) | REALM | End-to-end learned retrieval | ✅ Ready |
| [42](./42-retro) | RETRO | Chunked cross-attention over a trillion-token store | ✅ Ready |
| [43](./43-atlas) | Atlas | Jointly trained Contriever + Fusion-in-Decoder | ✅ Ready |
| [44](./44-fusion-in-decoder) | Fusion-in-Decoder | Encode passages separately, fuse in the decoder | ✅ Ready |
| [45](./45-raft) | RAFT | Fine-tunes the generator on oracle documents | ✅ Ready |
| [46](./46-search-r1-reasoning-rag) | Search-R1 / Reasoning RAG | RL-trained interleaved think/search tokens | ✅ Ready |
| [47](./47-webgpt-tool-augmented-lm) | WebGPT / Tool-Augmented LM | Learned browser actions via RLHF | ✅ Ready |

### Operational and compliance

| # | Template | What it does | Status |
|---|---|---|---|
| [48](./48-verifiable-citation-rag) | Verifiable / Citation RAG | Per-claim NLI attribution verification | ✅ Ready |
| [49](./49-privacy-preserving-rag) | Privacy-Preserving RAG | On-device embedding, DP noise, federated retrieval | ✅ Ready |
| [50](./50-streaming-real-time-rag) | Streaming / Real-Time RAG | Event stream to index in seconds | ✅ Ready |
| [51](./51-surge) | SURGE | Schema-constrained generation with per-field grounding | ✅ Ready |
| [52](./52-recursive-document-summarization-rag) | Recursive Document Summarization RAG | Multi-level summary tree with query routing | ✅ Ready |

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

All 52 templates are built on the same engine, vendored into each folder so it runs
alone. Completed templates 01–05 add to it: template 03 adds `core/modular/`, because the modular pipeline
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
  architectures/  executable strategy implementations for the additional templates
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

The engine and the 52 finished templates are built on patterns from the published literature
and mainstream open-source projects — LangChain, LlamaIndex, Haystack, Microsoft GraphRAG,
LightRAG, RAGFlow, DSPy, ColBERT, RAPTOR and others. The modular pipeline follows the
five-stage decomposition in *Modular RAG: Transforming RAG Systems into LEGO-like Reconfigurable
Frameworks* (Gao et al., 2024), and the index-time encoding in *Cache-Augmented
Generation* (Shi et al., 2024). Each template credits its origins in its
own README.
