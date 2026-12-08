"""Text utilities shared across the engine.

Tokenisation and the relevance threshold live here rather than inside the
offline fake model, because three unrelated parts of the engine need them:
the sparse store, the offline grader, and the modular pipeline. One copy
means the grader and the answer path cannot drift apart and disagree about
what "relevant" means.
"""

from __future__ import annotations

import re

# A retrieved passage counts as relevant when this share of the question
# tokens also appear in it. The grader, the answer path and the modular
# filter reasoner all read this one constant.
RELEVANCE_THRESHOLD = 0.34

STOPWORDS = {
    "a", "an", "the", "of", "to", "for", "and", "or", "is", "are", "was", "were", "be",
    "in", "on", "at", "by", "with", "what", "which", "who", "how", "when", "where", "do",
    "does", "did", "can", "i", "we", "you", "it", "that", "this", "about", "from", "our",
    "my", "me", "please", "tell", "show", "give",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-/\.]*")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens with stop words removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def overlap_ratio(query_tokens: set[str], text: str) -> float:
    """Share of the query tokens that also appear in a whole text."""
    if not query_tokens:
        return 0.0
    present = set(tokenize(text))
    return len(query_tokens & present) / len(query_tokens)


def best_overlap(query_tokens: set[str], text: str) -> float:
    """Highest per-sentence overlap between the query tokens and the text.

    The offline grader scores one sentence at a time, so relevance is a
    per-sentence property rather than a per-document one. Scoring a whole
    document would quietly disagree with the grader.
    """
    if not query_tokens:
        return 0.0
    best = 0.0
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        present = set(tokenize(sentence))
        if not present:
            continue
        best = max(best, len(query_tokens & present) / len(query_tokens))
    return best
