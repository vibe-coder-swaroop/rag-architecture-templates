from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..adapters.base import ChatLLM, Embedder
from ..config.schema import AppConfig
from ..store.base import VectorStore
from .chunker import chunk_document
from .contextual import ContextualPrefixer
from .loaders import load_dir
from .triage import classify


@dataclass
class IngestReport:
    documents: int = 0
    chunks_written: int = 0
    chunks_deleted: int = 0
    skipped_unchanged: int = 0
    routes: dict[str, int] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            "# Ingest report",
            "",
            f"- documents: {self.documents}",
            f"- chunks written: {self.chunks_written}",
            f"- chunks deleted: {self.chunks_deleted}",
            f"- unchanged (skipped): {self.skipped_unchanged}",
            "",
            "| page route | pages |",
            "|---|---|",
        ]
        for route, count in sorted(self.routes.items()):
            lines.append(f"| {route} | {count} |")
        if self.failures:
            lines += ["", "## Failures", *[f"- {f}" for f in self.failures]]
        return "\n".join(lines)


class IngestPipeline:
    def __init__(self, cfg: AppConfig, store: VectorStore, embedder: Embedder, llm: ChatLLM) -> None:
        self.cfg = cfg
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.prefixer = ContextualPrefixer(llm) if cfg.chunking.contextual_prefix else None

    def ingest_path(
        self,
        path: str | Path,
        tenant_id: str = "default",
        acl: list[str] | None = None,
        propagate_deletes: bool = True,
    ) -> IngestReport:
        report = IngestReport()
        root = Path(path)
        if not root.exists():
            report.failures.append(f"path not found: {root}")
            return report

        docs = load_dir(root, tenant_id=tenant_id, acl=acl)
        report.documents = len(docs)
        routes: Counter = Counter()

        existing = {c.chunk_id: c.content_hash for c in self.store.all_chunks(tenant_id)}
        seen_doc_ids: set[str] = set()
        to_write = []

        for doc in docs:
            seen_doc_ids.add(doc.doc_id)
            for page in doc.pages:
                routes[classify(page)] += 1
            try:
                chunks = chunk_document(
                    doc,
                    strategy=self.cfg.chunking.strategy,
                    size_tokens=self.cfg.chunking.size_tokens,
                    overlap_tokens=self.cfg.chunking.overlap_tokens,
                )
            except Exception as exc:  # noqa: BLE001 - reported, not swallowed
                report.failures.append(f"{doc.path}: {exc}")
                continue
            for chunk in chunks:
                if existing.get(chunk.chunk_id) == chunk.content_hash:
                    report.skipped_unchanged += 1
                    continue
                to_write.append(chunk)

        if self.prefixer and to_write:
            to_write = self.prefixer.apply(to_write)

        if to_write:
            vectors = self.embedder.embed([c.text for c in to_write])
            report.chunks_written = self.store.upsert(to_write, vectors)

        if propagate_deletes:
            stale = {
                c.doc_id
                for c in self.store.all_chunks(tenant_id)
                if c.doc_id not in seen_doc_ids and str(root) in c.doc_id
            }
            if stale:
                report.chunks_deleted = self.store.delete_by_doc(sorted(stale))

        report.routes = dict(routes)
        return report
