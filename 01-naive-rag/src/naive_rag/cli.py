"""Command line interface.

    python -m naive_rag ingest ./docs
    python -m naive_rag query "how do refunds work?"
    python -m naive_rag serve
    python -m naive_rag status
    python -m naive_rag reset
"""

from __future__ import annotations

import argparse
import json
import sys

from naive_rag.config import get_settings
from naive_rag.pipeline import build_pipeline


def _cmd_ingest(args: argparse.Namespace) -> int:
    pipeline = build_pipeline()
    report = pipeline.ingest(args.paths, reset=args.reset)
    print(json.dumps(report.to_dict(), indent=2))
    if report.chunks == 0:
        print("No chunks indexed. Check the paths and file types.", file=sys.stderr)
        return 1
    return 0


def _cmd_query(args: argparse.Namespace) -> int:
    pipeline = build_pipeline()
    response = pipeline.query(args.question, top_k=args.top_k)
    if args.json:
        print(json.dumps(response.to_dict(), indent=2))
        return 0

    print(response.answer)
    print()
    print("-" * 60)
    for citation in response.citations:
        print(f"[{citation.index}] {citation.source}  (score {citation.score:.3f})")
    print("-" * 60)
    timings = ", ".join(f"{k}={v:.0f}ms" for k, v in response.timings_ms.items())
    print(f"model={response.model}  {timings}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "naive_rag.api:app",
        host=args.host or settings.api_host,
        port=args.port or settings.api_port,
        reload=args.reload,
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    pipeline = build_pipeline()
    settings = get_settings()
    print(
        json.dumps(
            {
                "documents_in_store": pipeline.store.count(),
                "embedding_provider": settings.embedding_provider,
                "embedding_model": settings.embedding_model,
                "llm_provider": settings.llm_provider,
                "llm_model": settings.llm_model,
                "vector_store": settings.vector_store,
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "top_k": settings.top_k,
            },
            indent=2,
        )
    )
    return 0


def _cmd_reset(args: argparse.Namespace) -> int:
    pipeline = build_pipeline()
    pipeline.store.reset()
    print("Store cleared.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="naive-rag",
        description="Naive RAG - a production-shaped baseline RAG pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Index documents into the store.")
    ingest.add_argument("paths", nargs="+", help="Files or directories to index.")
    ingest.add_argument(
        "--reset", action="store_true", help="Clear the store before indexing."
    )
    ingest.set_defaults(func=_cmd_ingest)

    query = subparsers.add_parser("query", help="Ask the knowledge base a question.")
    query.add_argument("question", help="The question to answer.")
    query.add_argument("--top-k", type=int, default=None, help="Override top-k.")
    query.add_argument("--json", action="store_true", help="Emit JSON output.")
    query.set_defaults(func=_cmd_query)

    serve = subparsers.add_parser("serve", help="Run the HTTP API.")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true", help="Auto-reload on code changes.")
    serve.set_defaults(func=_cmd_serve)

    status = subparsers.add_parser("status", help="Show configuration and store size.")
    status.set_defaults(func=_cmd_status)

    reset = subparsers.add_parser("reset", help="Clear the vector store.")
    reset.set_defaults(func=_cmd_reset)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
