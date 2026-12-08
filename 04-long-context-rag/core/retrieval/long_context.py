"""Long-context retrieval: whole documents in the prompt, no top-k hop.

The usual pipeline chops a corpus into chunks, embeds them, ranks them and
puts the top five in the prompt. Long-context retrieval inverts that. A cheap
lexical pass picks the *documents* that matter, and then every chunk of those
documents goes into the prompt, in reading order, up to a character budget.

The trade is explicit and worth stating plainly. You spend prompt tokens on
every passage of a document instead of on five passages, and in exchange the
model sees the whole section the answer sits in, with the neighbouring rules
that give it meaning. Chunking survives only as a storage detail: the chunk
boundaries are re-assembled away before the model ever sees them.

The selection pass is deliberately lexical. A single BM25 query over the
corpus is one index lookup, against the embedding plus vector search that
top-k retrieval needs. The expensive part of this architecture is the prompt,
not the retrieval, so the retrieval should be cheap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config.schema import AppConfig
from ..ingest.chunker import approx_tokens
from ..store.base import Chunk, Filters, Hit, VectorStore


@dataclass
class DocumentScore:
    """Why a document was selected."""

    doc_id: str
    file: str
    score: float
    matched_chunks: int


@dataclass
class LongContextResult:
    """The documents and chunks that were packed into the prompt."""

    hits: list[Hit] = field(default_factory=list)
    documents: list[DocumentScore] = field(default_factory=list)
    stages: dict[str, int] = field(default_factory=dict)
    context_chars: int = 0
    context_tokens: int = 0
    truncated: bool = False
    refused: bool = False

    @property
    def chunk_ids(self) -> list[str]:
        return [hit.chunk.chunk_id for hit in self.hits]

    @property
    def top_score(self) -> float:
        return max((hit.score for hit in self.hits), default=0.0)

    @property
    def doc_ids(self) -> list[str]:
        return [doc.doc_id for doc in self.documents]


class LongContextRetriever:
    """Selects documents and packs them whole into the context."""

    def __init__(self, cfg: AppConfig, store: VectorStore) -> None:
        self.cfg = cfg
        self.store = store

    def _rank_documents(self, query: str, filters: Filters) -> tuple[list[DocumentScore], int]:
        """Aggregate the lexical shortlist into a document ranking."""
        candidates = self.store.sparse_search(query, self.cfg.long_context.candidate_chunks, filters)
        totals: dict[str, float] = {}
        counts: dict[str, int] = {}
        files: dict[str, str] = {}
        for hit in candidates:
            doc_id = hit.chunk.doc_id
            totals[doc_id] = totals.get(doc_id, 0.0) + hit.score
            counts[doc_id] = counts.get(doc_id, 0) + 1
            files.setdefault(doc_id, hit.chunk.file)
        ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
        selected = [
            DocumentScore(
                doc_id=doc_id,
                file=files.get(doc_id, doc_id),
                score=score,
                matched_chunks=counts.get(doc_id, 0),
            )
            for doc_id, score in ranked
            if score >= self.cfg.long_context.min_score
        ]
        return selected[: self.cfg.long_context.max_documents], len(candidates)

    def _chunks_by_document(self, filters: Filters) -> dict[str, list[Chunk]]:
        grouped: dict[str, list[Chunk]] = {}
        for chunk in self.store.all_chunks():
            if not filters.match(chunk):
                continue
            grouped.setdefault(chunk.doc_id, []).append(chunk)
        # Stable sort by file and page keeps the chunks of a page in the order
        # the chunker produced them, so the context reads in document order.
        for chunks in grouped.values():
            chunks.sort(key=lambda chunk: (chunk.file, chunk.page))
        return grouped

    def retrieve(self, query: str, filters: Filters | None = None) -> LongContextResult:
        """Select documents and pack every one of their chunks into the context."""
        settings = self.cfg.long_context
        filters = filters or Filters()
        result = LongContextResult()

        selected, candidate_count = self._rank_documents(query, filters)
        result.stages["candidates"] = candidate_count
        result.stages["documents"] = len(selected)
        if not selected:
            result.refused = True
            result.stages["packed"] = 0
            return result

        grouped = self._chunks_by_document(filters)
        budget = settings.max_chars
        used = 0
        for document in selected:
            for chunk in grouped.get(document.doc_id, []):
                cost = len(chunk.text)
                if used + cost > budget:
                    result.truncated = True
                    break
                result.hits.append(Hit(chunk, document.score, "long_context"))
                used += cost
            if result.truncated:
                break

        result.documents = selected
        result.context_chars = used
        result.context_tokens = approx_tokens(" ".join(hit.chunk.text for hit in result.hits))
        result.stages["packed"] = len(result.hits)
        return result
