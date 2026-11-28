"""Centrality over a passage-similarity graph: the course's PageRank-style idea, done properly."""
from __future__ import annotations

from dataclasses import replace

import networkx as nx
import numpy as np

from ..types import Passage


def _normalise_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


def suggest_threshold(embeddings: np.ndarray, quantile: float = 0.9, sample: int = 2000, seed: int = 0) -> float:
    """Similarity threshold at a quantile of pairwise cosines; embedding models differ wildly in scale."""
    x = _normalise_rows(embeddings)
    if len(x) > sample:
        x = x[np.random.default_rng(seed).choice(len(x), sample, replace=False)]
    sims = x @ x.T
    return float(np.quantile(sims[np.triu_indices(len(x), k=1)], quantile))


def similarity_graph(
    embeddings: np.ndarray,
    ids: list[str],
    threshold: float = 0.6,
    *,
    max_neighbors: int | None = 20,
    block: int = 1024,
) -> nx.Graph:
    """Undirected graph with an edge wherever cosine similarity >= ``threshold``.

    ``max_neighbors`` keeps only each node's strongest edges, so one generic
    passage cannot connect to everything; rows are processed in blocks to bound memory.
    """
    if len(ids) != len(embeddings):
        raise ValueError("ids and embeddings must have the same length")
    x = _normalise_rows(embeddings)
    g = nx.Graph()
    g.add_nodes_from(ids)
    for start in range(0, len(ids), block):
        sims = x[start : start + block] @ x.T
        for r, row in enumerate(sims):
            i = start + r
            row[i] = -1.0
            cand = np.flatnonzero(row >= threshold)
            if max_neighbors is not None and len(cand) > max_neighbors:
                cand = cand[np.argsort(-row[cand])[:max_neighbors]]
            for j in cand:
                g.add_edge(ids[i], ids[j], weight=float(row[j]))
    return g


def centrality_scores(
    embeddings: np.ndarray,
    ids: list[str],
    threshold: float = 0.6,
    *,
    damping: float = 0.85,
    max_neighbors: int | None = 20,
) -> dict[str, float]:
    """Weighted PageRank over the similarity graph, rescaled so the top passage scores 1.0."""
    g = similarity_graph(embeddings, ids, threshold, max_neighbors=max_neighbors)
    if g.number_of_nodes() == 0:
        return {}
    pr = nx.pagerank(g, alpha=damping, weight="weight")
    top = max(pr.values())
    return {k: v / top for k, v in pr.items()}


def course_centrality(embeddings: np.ndarray, ids: list[str]) -> dict[str, float]:
    """The course prototype's score: summed cosine distance to all others / max (lower = more central)."""
    x = _normalise_rows(embeddings)
    dist = (1.0 - x @ x.T).sum(axis=0)
    dist = dist / dist.max() if dist.max() > 0 else dist
    return {k: float(v) for k, v in zip(ids, dist)}


def _minmax(values: np.ndarray) -> np.ndarray:
    span = values.max() - values.min() if len(values) else 0.0
    return (values - values.min()) / span if span > 0 else np.zeros_like(values)


def boost_with_centrality(passages: list[Passage], scores: dict[str, float], alpha: float = 0.15) -> list[Passage]:
    """Blend min-max normalised retrieval scores with centrality: (1 - alpha) * rel + alpha * cent."""
    if not passages:
        return []
    rel = _minmax(np.array([p.score for p in passages], dtype=float))
    cent = _minmax(np.array([scores.get(p.chunk.id, 0.0) for p in passages], dtype=float))
    blended = (1 - alpha) * rel + alpha * cent
    order = np.argsort(-blended, kind="stable")
    return [
        replace(passages[i], score=float(blended[i]), rank=r, retriever=f"{passages[i].retriever}>central")
        for r, i in enumerate(order, start=1)
    ]
