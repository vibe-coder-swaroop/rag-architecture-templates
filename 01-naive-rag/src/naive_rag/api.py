"""FastAPI HTTP API.

Endpoints:
    GET  /health          - liveness probe
    GET  /status          - configuration and store size
    POST /ingest          - index documents
    POST /query           - ask a question
    POST /query/stream    - ask a question, streamed token by token
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from naive_rag.config import get_settings
from naive_rag.pipeline import build_pipeline

settings = get_settings()

app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description=(
        "Naive RAG - chunk, embed, retrieve and generate over your own documents. "
        "Every answer carries numbered citations back to the source passages."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline = None


def get_pipeline():
    """Lazily build the pipeline so importing the app stays cheap."""
    global _pipeline
    if _pipeline is None:
        _pipeline = build_pipeline(settings)
    return _pipeline


class IngestRequest(BaseModel):
    paths: list[str] = Field(
        ...,
        description="Files or directories to index.",
        examples=[["./docs"]],
    )
    reset: bool = Field(
        False, description="Clear the store before indexing."
    )


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["How does the refund policy work?"])
    top_k: int | None = Field(None, ge=1, le=50, description="Override top-k.")


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness probe."""
    return {"status": "ok"}


@app.get("/status")
def status() -> dict[str, Any]:
    """Current configuration and index size."""
    pipeline = get_pipeline()
    return {
        "documents_in_store": pipeline.store.count(),
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "vector_store": settings.vector_store,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.top_k,
    }


@app.post("/ingest")
def ingest(request: IngestRequest) -> dict[str, Any]:
    """Index documents into the vector store."""
    pipeline = get_pipeline()
    if not request.paths:
        raise HTTPException(status_code=400, detail="At least one path is required.")
    report = pipeline.ingest(request.paths, reset=request.reset)
    return report.to_dict()


@app.post("/query")
def query(request: QueryRequest) -> dict[str, Any]:
    """Answer a question from the indexed knowledge base."""
    pipeline = get_pipeline()
    if pipeline.store.count() == 0:
        raise HTTPException(
            status_code=409,
            detail="The knowledge base is empty. POST /ingest before querying.",
        )
    response = pipeline.query(request.question, top_k=request.top_k)
    return response.to_dict()


@app.post("/query/stream")
def query_stream(request: QueryRequest):
    """Answer a question, streaming the answer as server-sent events."""
    from fastapi.responses import StreamingResponse

    pipeline = get_pipeline()
    if pipeline.store.count() == 0:
        raise HTTPException(
            status_code=409,
            detail="The knowledge base is empty. POST /ingest before querying.",
        )

    def event_stream():
        response = pipeline.query(request.question, top_k=request.top_k)
        for piece in response.answer.split(" "):
            yield f"data: {piece} \n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
