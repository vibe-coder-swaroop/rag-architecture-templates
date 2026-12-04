"""End-to-end tests for the RAG pipeline."""

from __future__ import annotations

from naive_rag.pipeline import RAGPipeline


def test_ingest_indexes_documents(pipeline: RAGPipeline, sample_file):
    report = pipeline.ingest([str(sample_file)])
    assert report.documents == 1
    assert report.chunks >= 1
    assert report.store_count >= 1
    assert report.skipped == []


def test_ingest_missing_path_is_reported_as_skipped(pipeline: RAGPipeline):
    report = pipeline.ingest(["/does/not/exist.txt"])
    assert report.documents == 0
    assert report.chunks == 0
    assert len(report.skipped) == 1


def test_ingest_reset_clears_previous_documents(pipeline: RAGPipeline, sample_file):
    pipeline.ingest([str(sample_file)])
    assert pipeline.store.count() > 0
    report = pipeline.ingest([str(sample_file)], reset=True)
    assert report.store_count == report.chunks


def test_query_returns_answer_and_citations(pipeline: RAGPipeline, sample_file):
    pipeline.ingest([str(sample_file)])
    response = pipeline.query("How long do I have to request a refund?")

    assert response.answer
    assert response.citations
    assert response.citations[0].index == 1
    assert response.citations[0].source.endswith("policy.txt")
    assert all(0.0 <= c.score <= 1.0 for c in response.citations)


def test_query_on_empty_store_returns_no_citations(pipeline: RAGPipeline):
    response = pipeline.query("anything")
    assert response.citations == []
    assert "could not find" in response.answer.lower()


def test_query_respects_top_k(pipeline: RAGPipeline, sample_file):
    pipeline.ingest([str(sample_file)])
    response = pipeline.query("policy", top_k=1)
    assert len(response.citations) <= 1


def test_response_serialises_to_dict(pipeline: RAGPipeline, sample_file):
    pipeline.ingest([str(sample_file)])
    payload = pipeline.query("refund").to_dict()
    assert set(payload) == {
        "question", "answer", "citations", "model", "timings_ms", "used_fallback",
    }
    assert payload["citations"][0]["index"] == 1
