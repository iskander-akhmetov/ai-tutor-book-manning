"""Fusing several rankings into one: reciprocal rank fusion and normalised score fusion."""
from __future__ import annotations

from ..types import Passage
from .base import Retriever


def reciprocal_rank_fusion(rankings: list[list[Passage]], k: int = 60, top_k: int | None = None) -> list[Passage]:
    """Score each chunk by sum(1 / (k + rank)) over the rankings it appears in."""
    fused: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    first: dict[str, Passage] = {}
    for ranking in rankings:
        for rank, p in enumerate(ranking, 1):
            cid = p.chunk.id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            best_rank[cid] = min(best_rank.get(cid, rank), rank)
            first.setdefault(cid, p)
    order = sorted(fused, key=lambda c: (-fused[c], best_rank[c]))[:top_k]
    return [Passage(chunk=first[c].chunk, score=fused[c], rank=r, retriever="rrf") for r, c in enumerate(order, 1)]


def weighted_score_fusion(
    rankings: list[list[Passage]], weights: list[float] | None = None, normalize: bool = True, top_k: int | None = None
) -> list[Passage]:
    """Weighted sum of scores, min-max normalised per ranking unless ``normalize=False``.

    With ``normalize=False`` this reproduces the course prototype's summed scores, whose
    result depends on how each retriever happens to scale its numbers.
    """
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = {}
    first: dict[str, Passage] = {}
    for w, ranking in zip(weights, rankings):
        if not ranking:
            continue
        scores = [p.score for p in ranking]
        lo, hi = min(scores), max(scores)
        for p in ranking:
            s = (p.score - lo) / (hi - lo) if normalize and hi > lo else (1.0 if normalize else p.score)
            fused[p.chunk.id] = fused.get(p.chunk.id, 0.0) + w * s
            first.setdefault(p.chunk.id, p)
    order = sorted(fused, key=lambda c: -fused[c])[:top_k]
    return [Passage(chunk=first[c].chunk, score=fused[c], rank=r, retriever="weighted") for r, c in enumerate(order, 1)]


class HybridRetriever:
    """Ask every retriever for ``fetch_k`` candidates and fuse them with RRF."""

    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], k_rrf: int = 60, fetch_k: int = 30):
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        self.retrievers = retrievers
        self.k_rrf = k_rrf
        self.fetch_k = fetch_k

    def search(self, query: str, k: int = 10) -> list[Passage]:
        rankings = [r.search(query, k=max(self.fetch_k, k)) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, k=self.k_rrf, top_k=k)
