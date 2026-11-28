"""Retrieval metrics (binary relevance) and a small evaluation loop."""
from __future__ import annotations

import math

from ..types import Chunk
from .base import Retriever, tokenize


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Share of the relevant chunks that appear in the top k."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def mrr(retrieved: list[str], relevant: set[str]) -> float:
    """Reciprocal rank of the first relevant chunk, 0 if none was retrieved."""
    for rank, cid in enumerate(retrieved, 1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Normalised discounted cumulative gain with gain 1 for relevant chunks."""
    dcg = sum(1.0 / math.log2(rank + 1) for rank, cid in enumerate(retrieved[:k], 1) if cid in relevant)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def per_query_results(retriever: Retriever, qrels: list[dict], k: int = 10) -> list[dict]:
    """One row per question with its metrics and retrieved ids, for failure analysis."""
    rows = []
    for q in qrels:
        relevant = set(q["relevant"])
        if not relevant:
            continue
        ids = [p.chunk.id for p in retriever.search(q["question"], k=k)]
        rows.append({
            "question": q["question"], "relevant": sorted(relevant), "retrieved": ids,
            "recall": recall_at_k(ids, relevant, k), "rr": mrr(ids, relevant), "ndcg": ndcg_at_k(ids, relevant, k),
        })
    return rows


def evaluate_retriever(retriever: Retriever, qrels: list[dict], k: int = 10) -> dict[str, float]:
    """Mean recall@k, MRR and nDCG@k over the questions that have at least one relevant chunk."""
    rows = per_query_results(retriever, qrels, k)
    n = len(rows) or 1
    return {
        f"recall@{k}": sum(r["recall"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
        f"ndcg@{k}": sum(r["ndcg"] for r in rows) / n,
        "n_queries": float(len(rows)),
    }


def source_key(source: str) -> str:
    """"Wikipedia: Augustus" -> "wikipedia: augustus"; "Gibbon, Decline and Fall, Vol. 1" -> "gibbon"."""
    s = source.strip().lower()
    return s if s.startswith("wikipedia:") else s.split(",")[0].strip()


def qrels_from_eval_set(eval_set: list[dict], chunks: list[Chunk], min_overlap: float = 0.5) -> list[dict]:
    """Silver qrels: chunks from a cited source that contain most of the gold answer's words.

    Out-of-scope questions are skipped. Review the result by hand before trusting it.
    """
    chunk_terms = [set(tokenize(c.text)) for c in chunks]
    chunk_keys = [source_key(c.source) for c in chunks]
    qrels = []
    for item in eval_set:
        if item.get("type") == "out_of_scope":
            continue
        answer_terms = set(tokenize(item["answer"]))
        keys = {source_key(s) for s in item.get("sources", [])}
        relevant = [
            c.id for c, terms, key in zip(chunks, chunk_terms, chunk_keys)
            if answer_terms and (not keys or key in keys)
            and len(answer_terms & terms) / len(answer_terms) >= min_overlap
        ]
        qrels.append({"id": item.get("id"), "question": item["question"], "relevant": relevant})
    return qrels
