from __future__ import annotations

from ..store.base import Hit


def reciprocal_rank_fusion(runs: list[list[Hit]], k: int = 60) -> list[Hit]:
    scores: dict[str, float] = {}
    best: dict[str, Hit] = {}
    for run in runs:
        for rank, hit in enumerate(run, start=1):
            cid = hit.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in best:
                best[cid] = hit
    fused = []
    for cid, score in sorted(scores.items(), key=lambda x: -x[1]):
        hit = best[cid]
        fused.append(Hit(hit.chunk, score, "fused"))
    return fused


def normalise(hits: list[Hit]) -> list[Hit]:
    if not hits:
        return hits
    top = max(h.score for h in hits) or 1.0
    low = min(h.score for h in hits)
    span = (top - low) or 1.0
    return [Hit(h.chunk, (h.score - low) / span, h.source) for h in hits]
