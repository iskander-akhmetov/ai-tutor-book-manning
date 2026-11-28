"""Retrieval-only evaluation on the full corpus against the two-labeller qrels.

Compares BM25, dense e5, RRF hybrid and hybrid plus cross-encoder reranking with recall@k, hit@k, MRR and
nDCG@k, on the agreed (strict) labels and on the union of both labellers (lenient), overall and by question
type. Results go to reports/retrieval/.

    python scripts/run_retrieval_eval.py
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aitutor.eval.datasets import load_eval_set  # noqa: E402
from aitutor.ingest.store import load_chunks  # noqa: E402
from aitutor.retrieve.bm25 import BM25Retriever  # noqa: E402
from aitutor.retrieve.dense import DenseRetriever, Embedder  # noqa: E402
from aitutor.retrieve.hybrid import HybridRetriever  # noqa: E402
from aitutor.retrieve.metrics import mrr, ndcg_at_k, recall_at_k  # noqa: E402
from aitutor.retrieve.rerank import CrossEncoderReranker  # noqa: E402


class Reranked:
    name = "hybrid+rerank"

    def __init__(self, retriever, reranker, fetch_k: int = 30):
        self.retriever, self.reranker, self.fetch_k = retriever, reranker, fetch_k

    def search(self, query: str, k: int = 10):
        return self.reranker.rerank(query, self.retriever.search(query, k=self.fetch_k), top_k=k)


def scores(ids: list[str], relevant: set[str], k: int) -> dict[str, float]:
    return {f"recall@{k}": recall_at_k(ids, relevant, k), f"hit@{k}": float(bool(set(ids[:k]) & relevant)),
            "mrr": mrr(ids[:k], relevant), f"ndcg@{k}": ndcg_at_k(ids, relevant, k)}


def average(rows: list[dict]) -> dict[str, float]:
    return {m: round(statistics.fmean(r[m] for r in rows), 3) for m in rows[0]} | {"n": len(rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks_rome_en.jsonl")
    ap.add_argument("--eval-set", default="eval_sets/rome_en.jsonl")
    ap.add_argument("--qrels", default="eval_sets/rome_en_qrels.jsonl")
    ap.add_argument("--index", default="data/index/e5_rome")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--out", default="reports/retrieval")
    args = ap.parse_args()

    chunks = load_chunks(args.chunks)
    types = {q["id"]: q["type"] for q in load_eval_set(args.eval_set)}
    qrels = [json.loads(l) for l in open(args.qrels, encoding="utf-8")]
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever.load(args.index, chunks, embedder=Embedder(device="cuda"))
    hybrid = HybridRetriever([bm25, dense])
    systems = {"bm25": bm25, "dense-e5": dense, "hybrid-rrf": hybrid,
               "hybrid+rerank": Reranked(hybrid, CrossEncoderReranker(device="cuda"))}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary, per_query = {}, []
    for name, system in systems.items():
        strict, lenient, by_type = [], [], {}
        for q in qrels:
            ids = [p.chunk.id for p in system.search(q["question"], k=args.k)]
            s = scores(ids, set(q["relevant"]), args.k)
            strict.append(s)
            lenient.append(scores(ids, set(q["relevant"]) | set(q["disputed"]), args.k))
            by_type.setdefault(types[q["id"]], []).append(s)
            per_query.append({"system": name, "id": q["id"], "type": types[q["id"]], "retrieved": ids, **s})
        summary[name] = {"strict": average(strict), "lenient": average(lenient),
                         "by_type": {t: average(rows) for t, rows in sorted(by_type.items())}}
        print(name, json.dumps(summary[name]["strict"]), "lenient", json.dumps(summary[name]["lenient"]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "per_query.jsonl").write_text("\n".join(json.dumps(r) for r in per_query) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
