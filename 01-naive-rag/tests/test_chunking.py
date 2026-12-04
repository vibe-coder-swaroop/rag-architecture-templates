"""Tests for the recursive character splitter."""

from __future__ import annotations

import pytest

from naive_rag.chunking import RecursiveCharacterSplitter


def test_short_text_is_one_chunk():
    splitter = RecursiveCharacterSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text("A short paragraph.")
    assert chunks == ["A short paragraph."]


def test_empty_text_returns_nothing():
    splitter = RecursiveCharacterSplitter()
    assert splitter.split_text("") == []
    assert splitter.split_text("   \n  ") == []


def test_long_text_is_split_under_budget():
    splitter = RecursiveCharacterSplitter(chunk_size=100, chunk_overlap=20)
    text = "Sentence number {}. ".format(0) * 1
    text = " ".join(f"Sentence number {i}." for i in range(60))
    chunks = splitter.split_text(text)
    assert len(chunks) > 1
    assert all(len(chunk) <= 120 for chunk in chunks)


def test_paragraph_boundaries_are_respected():
    splitter = RecursiveCharacterSplitter(chunk_size=120, chunk_overlap=0)
    text = "\n\n".join(["A" * 80, "B" * 80, "C" * 80])
    chunks = splitter.split_text(text)
    assert len(chunks) == 3


def test_overlap_is_carried_between_chunks():
    splitter = RecursiveCharacterSplitter(chunk_size=100, chunk_overlap=30)
    text = " ".join(f"word{i:03d}" for i in range(80))
    chunks = splitter.split_text(text)
    assert len(chunks) > 2
    # Some trailing content of one chunk should reappear at the start of the next.
    assert chunks[0][-10:] in chunks[1][:40]


def test_invalid_configuration_raises():
    with pytest.raises(ValueError):
        RecursiveCharacterSplitter(chunk_size=0)
    with pytest.raises(ValueError):
        RecursiveCharacterSplitter(chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ValueError):
        RecursiveCharacterSplitter(chunk_size=100, chunk_overlap=100)
