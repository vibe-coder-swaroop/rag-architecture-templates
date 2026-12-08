from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Provider = Literal["fake", "openai", "anthropic", "ollama", "local"]


class ModelRef(BaseModel, extra="forbid"):
    provider: Provider = "fake"
    name: str = "fake-chat"
    base_url: str | None = None
    api_key_env: str | None = None


class Models(BaseModel, extra="forbid"):
    chat: ModelRef = ModelRef()
    embeddings: ModelRef = ModelRef(name="fake-embed")
    reranker: ModelRef | None = None
    nli: ModelRef | None = None
    vision: ModelRef | None = None


class Chunking(BaseModel, extra="forbid"):
    strategy: Literal["recursive", "by_row", "by_page"] = "recursive"
    size_tokens: int = 800
    overlap_tokens: int = 100
    contextual_prefix: bool = False


class Retrieval(BaseModel, extra="forbid"):
    store: Literal["memory", "chroma", "qdrant"] = "memory"
    collection: str = "rag_suite"
    mode: Literal["dense", "hybrid"] = "hybrid"
    k_retrieve: int = 30
    k_final: int = 5
    min_score: float = 0.15
    rerank: bool = True
    rrf_k: int = 60
    query_rewrite: bool = False
    numeric_boost_tables: float = 0.0


class Generation(BaseModel, extra="forbid"):
    max_tokens: int = 700
    temperature: float = 0.0
    fallback_message: str = "I could not find that in the provided documents."
    citation_style: Literal["inline", "claims_table"] = "inline"
    tone: str | None = None
    disclaimer: str | None = None
    # How many characters of retrieved context may be handed to the model.
    # Top-k retrieval needs a small budget; long-context retrieval needs a
    # large one, because the whole document goes in.
    context_max_chars: int = 12000


class Memory(BaseModel, extra="forbid"):
    enabled: bool = False
    backend: Literal["memory", "redis"] = "memory"
    last_turns: int = 6
    summarise_after: int = 10
    ttl_seconds: int = 3600
    rate_limit_per_minute: int = 10
    handoff_message: str = "A colleague will reply within one working day."
    handoff_contact: str = "support@example.com"
    languages: list[str] = Field(default_factory=lambda: ["en"])


class Sql(BaseModel, extra="forbid"):
    enabled: bool = False
    dsn_env: str = "SQL_DSN"
    dsn_default: str = "sqlite:///data/generated/northwind/orders.db"
    allowed_tables: list[str] = Field(default_factory=list)
    row_limit: int = 200
    timeout_seconds: int = 10
    admin_shows_sql: bool = True
    few_shot_k: int = 3


class Agent(BaseModel, extra="forbid"):
    enabled: bool = False
    max_steps: int = 5
    max_retries: int = 1
    max_tokens_per_query: int = 8000
    web_search: bool = False
    verify: bool = False
    tool_allowlist: list[str] = Field(default_factory=lambda: ["retrieve"])


class Verify(BaseModel, extra="forbid"):
    enabled: bool = False
    unsupported_action: Literal["remove", "flag"] = "flag"
    entail_threshold: float = 0.5
    faithfulness_target: float = 0.95
    retention_days: int = 90
    audit_path: str = "data/generated/audit.db"


class Tenancy(BaseModel, extra="forbid"):
    enabled: bool = False
    jwt_secret_env: str = "JWT_SECRET"
    jwt_secret_default: str = "dev-secret-change-me"
    pii_redaction: bool = True
    local_only: bool = False
    sync_root: str = "data/generated/northwind/tenants"


class LongContext(BaseModel, extra="forbid"):
    """Whole-document context packing.

    A lexical pass selects the documents that matter, and every chunk of
    those documents is packed into the prompt in document order.
    """

    enabled: bool = False
    max_documents: int = 3
    candidate_chunks: int = 30
    max_chars: int = 50000
    min_score: float = 0.0


class AppConfig(BaseModel, extra="forbid"):
    variant: str
    title: str = "RAG service"
    docs_path: str = "data/generated/northwind/docs"
    eval_set: str = ""
    models: Models = Models()
    chunking: Chunking = Chunking()
    retrieval: Retrieval = Retrieval()
    generation: Generation = Generation()
    memory: Memory = Memory()
    sql: Sql = Sql()
    agent: Agent = Agent()
    verify: Verify = Verify()
    tenancy: Tenancy = Tenancy()
    long_context: LongContext = LongContext()
    log_level: str = "INFO"

    def config_hash(self) -> str:
        import hashlib
        import json

        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]
