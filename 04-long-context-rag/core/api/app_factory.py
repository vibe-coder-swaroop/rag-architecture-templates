from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from ..adapters.base import ChatLLM, Embedder
from ..adapters.registry import build_embedder, build_llm, build_nli, build_reranker
from ..agent.graph import AgentGraph
from ..config.schema import AppConfig
from ..generation.generate import Generator
from ..ingest.pipeline import IngestPipeline
from ..memory.rewrite import rewrite_follow_up
from ..memory.session import MemorySessionStore
from ..observability.logging import configure, log_query
from ..observability.traces import TraceStore
from ..retrieval.long_context import LongContextRetriever
from ..retrieval.pipeline import RetrievalPipeline, RetrievalResult
from ..sql.agent_sql import SQLAssistant
from ..store.base import Filters, VectorStore, build_store
from ..tenancy.auth import Principal
from ..tenancy.rbac import retrieval_filters
from ..tenancy.sync import TenantManager
from ..verify.audit import AuditStore
from ..verify.claims import Verifier
from .deps import optional_principal_dependency, principal_dependency
from .schemas import ChatRequest, IngestRequest


@dataclass
class Runtime:
    cfg: AppConfig
    llm: ChatLLM
    embedder: Embedder
    store: VectorStore
    ingest: IngestPipeline
    retrieval: RetrievalPipeline
    generator: Generator
    sessions: MemorySessionStore
    traces: TraceStore
    sql: SQLAssistant | None = None
    agent: AgentGraph | None = None
    verifier: Verifier | None = None
    audit: AuditStore | None = None
    tenants: TenantManager | None = None
    long_context: LongContextRetriever | None = None


def build_runtime(cfg: AppConfig) -> Runtime:
    llm = build_llm(cfg.models.chat)
    embedder = build_embedder(cfg.models.embeddings)
    reranker = build_reranker(cfg.models.reranker)
    nli = build_nli(cfg.models.nli)

    store = build_store(cfg.retrieval.store, cfg.retrieval.collection, embedder.dim)
    ingest = IngestPipeline(cfg, store, embedder, llm)
    retrieval = RetrievalPipeline(cfg, store, embedder, reranker)
    generator = Generator(cfg, llm)
    sessions = MemorySessionStore(cfg.memory.ttl_seconds, cfg.memory.rate_limit_per_minute)
    traces = TraceStore()

    sql = SQLAssistant(cfg, llm) if cfg.sql.enabled else None
    verifier = Verifier(llm, nli, cfg.verify.entail_threshold) if cfg.verify.enabled and nli else None
    audit = AuditStore(cfg.verify.audit_path) if cfg.verify.enabled or cfg.tenancy.enabled else None
    agent = (
        AgentGraph(
            llm,
            retrieval,
            generator,
            sql,
            cfg.agent.max_steps,
            cfg.agent.max_retries,
            cfg.agent.max_tokens_per_query,
        )
        if cfg.agent.enabled
        else None
    )
    tenants = TenantManager(ingest, store, cfg.tenancy.sync_root, audit) if cfg.tenancy.enabled else None
    long_context = LongContextRetriever(cfg, store) if cfg.long_context.enabled else None

    return Runtime(
        cfg, llm, embedder, store, ingest, retrieval, generator,
        sessions, traces, sql, agent, verifier, audit, tenants, long_context,
    )


def _filters(data: dict) -> Filters:
    allowed = {"doc_type", "date_from", "date_to", "kind"}
    return Filters(**{k: v for k, v in data.items() if k in allowed})


def _request_filters(req: ChatRequest, principal: Principal | None) -> Filters:
    """Resolve the filters for a request, narrowed by the caller's roles."""
    allowed = {"doc_type", "date_from", "date_to", "kind"}
    if principal:
        return retrieval_filters(
            principal, **{k: v for k, v in req.filters.items() if k in allowed}
        )
    return _filters(req.filters)


def create_app(cfg: AppConfig) -> FastAPI:
    app = FastAPI(title=cfg.title, version="1.0.0")
    runtime = build_runtime(cfg)
    app.state.runtime = runtime
    logger = configure(cfg.log_level)
    secret = os.environ.get(cfg.tenancy.jwt_secret_env, cfg.tenancy.jwt_secret_default)
    principal_dep = principal_dependency(secret)
    # When tenancy is off, still resolve a principal through a dependency so
    # FastAPI keeps the request body flat rather than nesting it.
    auth_dep = principal_dep if cfg.tenancy.enabled else optional_principal_dependency(secret)

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "variant": cfg.variant,
            "store": cfg.retrieval.store,
            "chunks": runtime.store.count(),
            "config_hash": cfg.config_hash(),
        }

    if cfg.long_context.enabled:

        @app.post("/context")
        def context(req: ChatRequest, principal: Principal | None = Depends(auth_dep)):
            """Show what would be packed into the prompt, without generating.

            Worth having in front of a client: with long-context retrieval the
            prompt is the expensive part, and you want to see what is going
            into it before you pay for it.
            """
            retriever = runtime.long_context
            if retriever is None:
                raise HTTPException(503, "long-context retrieval is disabled")
            packed = retriever.retrieve(req.query, _request_filters(req, principal))
            return {
                "query": req.query,
                "documents": [
                    {
                        "doc_id": doc.doc_id,
                        "file": doc.file,
                        "score": round(doc.score, 4),
                        "matched_chunks": doc.matched_chunks,
                    }
                    for doc in packed.documents
                ],
                "chunks": packed.chunk_ids,
                "context_chars": packed.context_chars,
                "context_tokens": packed.context_tokens,
                "truncated": packed.truncated,
                "stages": packed.stages,
            }

    @app.post("/ingest")
    def ingest(req: IngestRequest, principal: Principal | None = Depends(auth_dep)):
        tenant = principal.tenant_id if principal else (req.tenant_id or "default")
        acl = req.acl or (principal.roles if principal else ["all"])
        report = runtime.ingest.ingest_path(req.path, tenant_id=tenant, acl=acl)
        return report.__dict__

    @app.post("/chat")
    def chat(req: ChatRequest, principal: Principal | None = Depends(auth_dep)):
        started = time.perf_counter()
        trace_id = str(uuid.uuid4())
        tenant_id = principal.tenant_id if principal else "default"

        if cfg.memory.enabled:
            sid = req.session_id or trace_id
            if not runtime.sessions.allowed(sid):
                raise HTTPException(429, "rate limit exceeded")
            session = runtime.sessions.get(sid)
            if session.handed_off:
                return {"answer": cfg.memory.handoff_message, "handoff": True, "trace_id": trace_id}
            if any(term in req.query.lower() for term in ("human", "agent", "person", "representative")):
                session.handed_off = True
                return {
                    "answer": f"{cfg.memory.handoff_message} Contact: {cfg.memory.handoff_contact}",
                    "handoff": True,
                    "trace_id": trace_id,
                }
            query = rewrite_follow_up(runtime.llm, req.query, session.turns, cfg.memory.last_turns)
        else:
            sid, session, query = None, None, req.query

        filters = _request_filters(req, principal)

        payload: dict[str, Any]
        if runtime.long_context is not None:
            packed = runtime.long_context.retrieve(query, filters)
            retrieved = RetrievalResult(
                hits=packed.hits,
                stages=packed.stages,
                top_score=packed.top_score,
                refused=packed.refused,
            )
            generated = runtime.generator.generate(query, retrieved)
            payload = generated.to_dict() | {
                "trace_id": trace_id,
                "rewritten_query": query,
                "documents": [
                    {
                        "doc_id": doc.doc_id,
                        "file": doc.file,
                        "score": round(doc.score, 4),
                        "matched_chunks": doc.matched_chunks,
                    }
                    for doc in packed.documents
                ],
                "context_chars": packed.context_chars,
                "context_tokens": packed.context_tokens,
                "truncated": packed.truncated,
                "stages": packed.stages,
            }
            input_tokens = generated.input_tokens
            output_tokens = generated.output_tokens
            refused = generated.refused
            chunk_ids = packed.chunk_ids
        elif runtime.agent:
            result = runtime.agent.run(query, filters)
            payload = {
                "answer": result.answer,
                "route": result.route,
                "partial": result.partial,
                "steps": result.steps,
                "citations": result.citations,
                "trace_id": trace_id,
            }
            input_tokens = result.tokens
            output_tokens = 0
            refused = False
            chunk_ids = [c["chunk_id"] for c in result.citations]
        elif runtime.sql:
            admin = principal is not None and "admin" in principal.roles
            sql_result = runtime.sql.ask(query, admin=admin)
            payload = {
                "answer": sql_result.answer,
                "columns": sql_result.columns,
                "rows": sql_result.rows,
                "sql": sql_result.sql,
                "blocked": sql_result.blocked,
                "trace_id": trace_id,
            }
            input_tokens = output_tokens = 0
            refused = sql_result.blocked
            chunk_ids = []
        else:
            retrieved = runtime.retrieval.retrieve(query, filters)
            answer = runtime.generator.generate(query, retrieved)
            payload = answer.to_dict() | {"trace_id": trace_id, "rewritten_query": query}

            if runtime.verifier and not answer.refused:
                verified_text, claims, needs_review = runtime.verifier.verify(
                    answer,
                    cfg.verify.unsupported_action,
                )
                payload["answer"] = verified_text
                payload["claims"] = [c.__dict__ for c in claims]
                payload["needs_human_review"] = needs_review
                if runtime.audit:
                    payload["audit_id"] = runtime.audit.save(
                        req.query,
                        verified_text,
                        [c.__dict__ for c in answer.citations],
                        [c.__dict__ for c in claims],
                        runtime.llm.name,
                        cfg.config_hash(),
                        tenant_id,
                        needs_review,
                    )

            input_tokens = answer.input_tokens
            output_tokens = answer.output_tokens
            refused = answer.refused
            chunk_ids = retrieved.chunk_ids

            if session:
                if retrieved.refused:
                    session.low_confidence_count += 1
                else:
                    session.low_confidence_count = 0
                if session.low_confidence_count >= 2:
                    session.handed_off = True
                    payload = {
                        "answer": cfg.memory.handoff_message,
                        "handoff": True,
                        "trace_id": trace_id,
                    }

        if cfg.memory.enabled and sid:
            runtime.sessions.add_turn(sid, "user", req.query)
            runtime.sessions.add_turn(sid, "assistant", payload["answer"])

        latency = (time.perf_counter() - started) * 1000
        trace = {
            "trace_id": trace_id,
            "variant": cfg.variant,
            "tenant_id": tenant_id,
            "latency_ms": round(latency, 2),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": 0.0,
            "chunk_ids": chunk_ids,
            "refused": refused,
        }
        runtime.traces.add(trace)
        log_query(logger, **trace)
        return payload

    @app.post("/chat/stream")
    def chat_stream(req: ChatRequest):
        def events():
            result = runtime.agent.run(req.query) if runtime.agent else None
            text = result.answer if result else "Streaming is enabled for the agentic variant."
            for token in text.split():
                yield f"data: {json.dumps({'token': token + ' '})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/admin/traces")
    def traces(limit: int = 100):
        return runtime.traces.list(limit)

    @app.get("/admin/review")
    def review():
        return runtime.audit.review_items() if runtime.audit else []

    if cfg.tenancy.enabled:
        @app.post("/admin/tenants/{tenant_id}/sync")
        def sync_tenant(tenant_id: str, principal: Principal = Depends(principal_dep)):
            if "admin" not in principal.roles or principal.tenant_id != tenant_id:
                raise HTTPException(403, "admin role for this tenant required")
            if runtime.tenants is None:
                raise HTTPException(503, "tenant manager unavailable")
            return runtime.tenants.sync(tenant_id).__dict__

        @app.delete("/admin/tenants/{tenant_id}")
        def delete_tenant(tenant_id: str, principal: Principal = Depends(principal_dep)):
            if "admin" not in principal.roles or principal.tenant_id != tenant_id:
                raise HTTPException(403, "admin role for this tenant required")
            if runtime.tenants is None:
                raise HTTPException(503, "tenant manager unavailable")
            return runtime.tenants.offboard(tenant_id)

    if cfg.memory.enabled:
        @app.post("/webhook/whatsapp")
        async def whatsapp(request: Request, x_hub_signature_256: str | None = Header(default=None)):
            body = await request.body()
            app_secret = os.environ.get("WHATSAPP_APP_SECRET", "")
            expected = "sha256=" + hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
            if not app_secret or not x_hub_signature_256 or not hmac.compare_digest(expected, x_hub_signature_256):
                raise HTTPException(403, "invalid webhook signature")
            return {"accepted": True}

    @app.get("/", response_class=HTMLResponse)
    def root():
        return f"""<!doctype html><html><body>
        <h1>{cfg.title}</h1><p>Open <a href="/docs">/docs</a> for the API.</p>
        </body></html>"""

    return app
