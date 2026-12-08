"""Tests for the corpus prefix cache."""

from __future__ import annotations

import pytest

from core.api.app_factory import build_runtime
from core.cache.local import LocalPrefixCache
from core.config.loader import load_config
from core.store.base import Chunk

CONFIG = "variants/t11_cache_augmented/config.yaml"


def _chunk(chunk_id: str, text: str, content_hash: str, doc_id: str = "doc.md") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        doc_id=doc_id,
        file=doc_id,
        content_hash=content_hash,
    )


@pytest.fixture(scope="module")
def runtime():
    cfg = load_config(CONFIG)
    rt = build_runtime(cfg)
    rt.ingest.ingest_path(cfg.docs_path)
    return rt


def test_the_cache_holds_the_whole_corpus(runtime):
    cache = runtime.cache
    cache.build(runtime.store.all_chunks())
    assert cache.stats()["entries"] == len(runtime.store.all_chunks())
    assert cache.stats()["documents"] == len({c.doc_id for c in runtime.store.all_chunks()})


def test_the_corpus_is_encoded_once_and_reused(runtime):
    cache = LocalPrefixCache()
    chunks = runtime.store.all_chunks()
    cache.build(chunks)
    for _ in range(5):
        cache.lookup("What is the price of NF-4471-B?", 5)
    stats = cache.stats()
    assert stats["builds"] == 1
    assert stats["encodings"] == len(chunks)
    assert stats["queries"] == 5
    assert stats["hits"] == 5


def test_a_query_never_reads_the_corpus_store(runtime, monkeypatch):
    cache = runtime.cache
    cache.build(runtime.store.all_chunks())

    def forbidden(*args, **kwargs):
        raise AssertionError("the query path must not read the corpus store")

    monkeypatch.setattr(runtime.store, "sparse_search", forbidden)
    monkeypatch.setattr(runtime.store, "dense_search", forbidden)
    lookup = cache.lookup("What is the price of NF-4471-B?", 5)
    assert lookup.hits
    assert lookup.served_from_cache is True


def test_the_cache_serves_the_corpus_as_it_was_at_build_time():
    cache = LocalPrefixCache()
    cache.build([_chunk("c1", "The list price is 184.50 pounds.", "h1")])
    assert cache.lookup("What is the price?", 5).hits[0].chunk.text.endswith("pounds.")

    # The corpus changed, but the cache has not been told yet.
    cache.build([_chunk("c1", "The list price is 199.00 pounds.", "h2")])
    assert cache.lookup("What is the price?", 5).hits[0].chunk.text.endswith("pounds.")


def test_a_refresh_rebuilds_only_what_changed():
    cache = LocalPrefixCache()
    cache.build([_chunk("c1", "alpha", "h1"), _chunk("c2", "beta", "h2")])
    report = cache.refresh([_chunk("c1", "alpha", "h1"), _chunk("c2", "beta changed", "h3")])
    assert report.rebuilt == 1
    assert report.unchanged == 1
    assert report.removed == 0
    assert cache.entries["c2"].chunk.text == "beta changed"


def test_a_refresh_drops_a_deleted_document():
    cache = LocalPrefixCache()
    cache.build([_chunk("c1", "alpha", "h1", "a.md"), _chunk("c2", "beta", "h2", "b.md")])
    report = cache.refresh([_chunk("c1", "alpha", "h1", "a.md")])
    assert report.removed == 1
    assert cache.stats()["entries"] == 1
    assert cache.stats()["documents"] == 1


def test_invalidate_drops_one_document():
    cache = LocalPrefixCache()
    cache.build([_chunk("c1", "alpha", "h1", "a.md"), _chunk("c2", "beta", "h2", "b.md")])
    assert cache.invalidate("a.md") == 1
    assert cache.stats()["entries"] == 1


def test_the_prefix_hash_is_stable_for_the_same_selection(runtime):
    cache = runtime.cache
    cache.build(runtime.store.all_chunks())
    first = cache.lookup("What is the price of NF-4471-B?", 5)
    second = cache.lookup("What is the price of NF-4471-B?", 5)
    assert first.prefix_hash == second.prefix_hash
    assert first.prefix_hash


def test_an_empty_cache_misses():
    cache = LocalPrefixCache()
    lookup = cache.lookup("What is the price of NF-4471-B?", 5)
    assert lookup.hits == []
    assert lookup.served_from_cache is False
    assert cache.stats()["misses"] == 1


def test_attend_all_returns_the_whole_corpus(runtime):
    cache = runtime.cache
    cache.build(runtime.store.all_chunks())
    lookup = cache.attend_all()
    assert len(lookup.hits) == len(runtime.store.all_chunks())
    assert "whole cached corpus attended" in lookup.notes
