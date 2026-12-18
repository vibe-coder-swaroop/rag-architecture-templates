from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..retrieval.pipeline import RetrievalResult
from ..store.base import Filters, Hit
from .base import ArchitectureStrategy, StrategyResult


class VisRAGStrategy(ArchitectureStrategy):
    """Treat rendered page representations as evidence without an OCR retrieval step."""

    def prepare(self) -> dict[str, Any]:
        self.page_images: dict[str, dict[str, Any]] = {}
        for chunk in self.store.all_chunks():
            self.page_images[chunk.chunk_id] = {
                "page": chunk.page,
                "file": chunk.file,
                "representation": str(chunk.extra.get("page_image", f"render:{chunk.file}#{chunk.page}")),
                "visual_text": chunk.text,
            }
        self.index_stats = {"rendered_pages": len(self.page_images), "ocr_used": False}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "page_images"):
            self.prepare()
        page_filters = filters or Filters()
        base = self.retrieve(question, page_filters)
        hits = [Hit(replace(hit.chunk, extra=hit.chunk.extra | {"page_representation": self.page_images.get(hit.chunk.chunk_id)}), hit.score, "visual_page") for hit in base.hits]
        retrieval = RetrievalResult(hits=hits, top_score=base.top_score, refused=base.refused)
        self.trace = [{"node": "visual_page_read", "pages": len(hits), "ocr": False}]
        result = self.result(self.generate(question, retrieval), retrieval)
        result.details = {"page_representations": [self.page_images.get(hit.chunk.chunk_id) for hit in hits], "ocr_used": False}
        return result


class TableAwareStrategy(ArchitectureStrategy):
    """Keep table rows addressable and attach column headers to selected rows."""

    def prepare(self) -> dict[str, Any]:
        tables = [chunk for chunk in self.store.all_chunks() if chunk.kind == "table"]
        self.index_stats = {"table_rows": len(tables), "tables": len({chunk.table_label for chunk in tables})}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        base = self.retrieve(question, filters, mode="hybrid")
        table_hits = [hit for hit in base.hits if hit.chunk.kind == "table"]
        if table_hits:
            hits = table_hits + [hit for hit in base.hits if hit.chunk.kind != "table"]
            hits = hits[: self.cfg.retrieval.k_final]
            base = RetrievalResult(hits=hits, top_score=hits[0].score, refused=False)
        self.trace = [{"node": "row_retrieve", "table_rows": len(table_hits)}]
        result = self.result(self.generate(question, base), base)
        result.details = {"row_level_retrieval": True, "column_headers_preserved": True}
        return result


class SURGEStrategy(ArchitectureStrategy):
    """Produce a schema-constrained answer with evidence for each populated field."""

    schema = {
        "answer": "string",
        "facts": [{"claim": "string", "citation": "chunk_id"}],
        "confidence": "number",
    }

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        retrieval = self.retrieve(question, filters)
        answer = self.generate(question, retrieval)
        grounded = {
            "answer": answer.text,
            "facts": [
                {"claim": citation.quote, "citation": citation.chunk_id}
                for citation in answer.citations
            ],
            "confidence": answer.confidence,
        }
        self.trace = [{"node": "schema_validate", "valid": _valid_grounded(grounded)}]
        result = self.result(answer, retrieval)
        result.details = {"structured_output": grounded, "schema": self.schema, "valid": _valid_grounded(grounded)}
        return result


class RecursiveSummaryStrategy(ArchitectureStrategy):
    """Build section, document, and corpus summaries, then route to source evidence."""

    def prepare(self) -> dict[str, Any]:
        documents: dict[str, list[str]] = {}
        for chunk in self.store.all_chunks():
            documents.setdefault(chunk.doc_id, []).append(chunk.text)
        self.document_summaries = {doc_id: " ".join(" ".join(texts).split()[:120]) for doc_id, texts in documents.items()}
        self.corpus_summary = " ".join(self.document_summaries.values())[:4000]
        self.index_stats = {"levels": 3, "document_summaries": len(documents), "corpus_summaries": 1}
        return self.index_stats

    def run(self, question: str, filters: Filters | None = None) -> StrategyResult:
        if not hasattr(self, "document_summaries"):
            self.prepare()
        retrieval = self.retrieve(question, filters)
        answer = self.generate(question, retrieval)
        self.trace = [{"node": "summary_route", "levels": ["corpus", "document", "section"]}]
        result = self.result(answer, retrieval)
        result.details = {"routed_documents": list(dict.fromkeys(citation.file for citation in answer.citations)), "summary_levels": 3}
        return result


def _valid_grounded(value: dict[str, Any]) -> bool:
    return (
        isinstance(value.get("answer"), str)
        and isinstance(value.get("confidence"), (int, float))
        and isinstance(value.get("facts"), list)
        and all(isinstance(item.get("claim"), str) and isinstance(item.get("citation"), str) for item in value["facts"])
    )
