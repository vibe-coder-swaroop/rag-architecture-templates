"""Tests for the long-context retrieval strategy."""

from __future__ import annotations

import pytest

from core.api.app_factory import build_runtime
from core.config.loader import load_config
from core.store.base import Filters

CONFIG = "variants/t10_long_context/config.yaml"
MANUAL = "operations-manual"


@pytest.fixture(scope="module")
def runtime():
    cfg = load_config(CONFIG)
    rt = build_runtime(cfg)
    rt.ingest.ingest_path(cfg.docs_path)
    return rt


def _manual_chunks(runtime):
    return [c for c in runtime.store.all_chunks() if MANUAL in c.file]


def test_the_operations_manual_is_stored_as_several_chunks(runtime):
    assert len(_manual_chunks(runtime)) > 1


def test_a_match_selects_the_whole_document(runtime):
    packed = runtime.long_context.retrieve("How many hours may a cold-chain shipment spend in transit?")
    packed_manual = [hit for hit in packed.hits if MANUAL in hit.chunk.file]
    assert len(packed_manual) == len(_manual_chunks(runtime))


def test_the_selection_is_lexical_not_vector(runtime):
    packed = runtime.long_context.retrieve("How many hours may a cold-chain shipment spend in transit?")
    assert packed.stages["candidates"] > 0
    assert packed.stages["documents"] >= 1
    assert packed.stages["packed"] >= packed.stages["documents"]


def test_top_k_retrieval_cannot_reach_the_same_ground(runtime):
    """A five-chunk shortlist cannot promise the whole document."""
    query = "How many hours may a cold-chain shipment spend in transit?"
    manual_ids = {c.chunk_id for c in _manual_chunks(runtime)}
    shortlist = {hit.chunk.chunk_id for hit in runtime.store.sparse_search(query, 5, Filters())}
    assert manual_ids - shortlist
    packed = runtime.long_context.retrieve(query, Filters())
    assert manual_ids <= {hit.chunk.chunk_id for hit in packed.hits}


def test_the_context_carries_more_than_the_matched_chunk(runtime):
    """The prompt holds the whole document, so procedures from other sections
    are available next to the one the question matched."""
    packed = runtime.long_context.retrieve("How many hours may a cold-chain shipment spend in transit?")
    text = " ".join(hit.chunk.text for hit in packed.hits)
    assert "48 hours" in text
    assert "90 minutes" in text
    assert "5000 pounds" in text


def test_the_context_is_packed_in_document_order(runtime):
    packed = runtime.long_context.retrieve("What is the maximum weight of a single carton?")
    counters = [
        int(hit.chunk.chunk_id.rsplit("-", 1)[1])
        for hit in packed.hits
        if MANUAL in hit.chunk.file
    ]
    assert counters == [1, 2, 3, 4]


def test_the_context_budget_is_respected(runtime):
    settings = runtime.cfg.long_context
    packed = runtime.long_context.retrieve("How much is a consignment insured to?")
    assert packed.context_chars <= settings.max_chars


def test_a_query_with_no_match_selects_nothing(runtime):
    packed = runtime.long_context.retrieve("zzzqqq nonexistent token sequence")
    assert packed.documents == []
    assert packed.refused is True
    assert packed.hits == []


def test_the_retriever_is_the_only_retrieval_path(runtime):
    assert runtime.long_context is not None
    assert runtime.cfg.long_context.enabled is True


def test_filters_are_applied_to_the_packed_chunks(runtime):
    packed = runtime.long_context.retrieve(
        "How much annual leave do full-time employees receive?",
        Filters(doc_type="handbook"),
    )
    assert packed.hits
    assert all(hit.chunk.doc_type == "handbook" for hit in packed.hits)
