"""Build relevance labels (qrels) for an evaluation set by pooling retrievers and asking two models.

For every answerable question the script pools candidate chunks from BM25, dense and hybrid search and
from the best-matching chunks of the works the question cites, then asks two local models from different
families whether each chunk states the key fact of the reference answer. A chunk is relevant when both
agree; disagreements are written out for a human to settle, and Cohen's kappa measures how far the two
labellers can be trusted.

    python scripts/label_relevance.py --models gpt-oss:20b gemma3:27b
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aitutor.eval.datasets import load_eval_set  # noqa: E402
from aitutor.ingest.store import load_chunks  # noqa: E402
from aitutor.llm import OpenAICompatibleClient  # noqa: E402
from aitutor.retrieve.bm25 import BM25Retriever  # noqa: E402
from aitutor.retrieve.dense import DenseRetriever, Embedder  # noqa: E402
from aitutor.retrieve.hybrid import HybridRetriever  # noqa: E402

LABEL_PROMPT = """You label search results for a history question-answering test.
Question: {question}
Reference answer: {answer}

Passage:
{passage}

Does the passage itself state the key fact of the reference answer, so that a reader could answer the question from this passage alone?
Reply with JSON only: {{"relevant": true}} or {{"relevant": false}}"""

REASONING = {"gpt-oss": "low"}


def load_dense(chunks, index_path: Path, device: str) -> DenseRetriever:
    embedder = Embedder(device=device)
    try:
        return DenseRetriever.load(index_path, chunks, embedder=embedder)
    except Exception:  # missing or stale index: rebuild it
        dense = DenseRetriever(chunks, embedder=embedder)
        dense.save(index_path)
        return dense


def cited_work(src: str) -> str:
    # "Gibbon, The History of ..., ch. 36" -> all Gibbon volumes; Wikipedia sources match chunk sources exactly
    return "Gibbon" if src.startswith("Gibbon") else src


def pool(question: dict, retrievers: dict, bm25_by_work: dict, depth: int) -> list:
    seen, out = set(), []
    for r in retrievers.values():
        for p in r.search(question["question"], k=depth):
            if p.chunk.id not in seen:
                seen.add(p.chunk.id)
                out.append(p.chunk)
    for work in dict.fromkeys(cited_work(s) for s in question.get("sources", [])):
        if work in bm25_by_work:
            for p in bm25_by_work[work].search(question["question"] + " " + question["answer"], k=8):
                if p.chunk.id not in seen:
                    seen.add(p.chunk.id)
                    out.append(p.chunk)
    return out


def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float:
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="data/chunks_rome_en.jsonl")
    ap.add_argument("--eval-set", default="eval_sets/rome_en.jsonl")
    ap.add_argument("--out", default="eval_sets/rome_en_qrels.jsonl")
    ap.add_argument("--index", default="data/index/e5_rome")
    ap.add_argument("--models", nargs=2, default=["gpt-oss:20b", "gemma3:27b"])
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--depth", type=int, default=15)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    chunks = load_chunks(args.chunks)
    items = [q for q in load_eval_set(args.eval_set) if q["type"] != "out_of_scope"]
    Path(args.index).parent.mkdir(parents=True, exist_ok=True)
    bm25 = BM25Retriever(chunks)
    dense = load_dense(chunks, Path(args.index), args.device)
    retrievers = {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever([bm25, dense])}
    by_work: dict[str, list] = {}
    for c in chunks:
        by_work.setdefault(cited_work(c.source), []).append(c)
    cited = {cited_work(s) for q in items for s in q.get("sources", [])}
    bm25_by_work = {w: BM25Retriever(by_work[w]) for w in cited if w in by_work}

    pools = {q["id"]: pool(q, retrievers, bm25_by_work, args.depth) for q in items}
    labels: dict[str, dict[str, list[bool]]] = {q["id"]: {} for q in items}
    t0 = time.perf_counter()
    for model in args.models:  # one model at a time so Ollama keeps a single model in GPU memory
        effort = next((e for prefix, e in REASONING.items() if model.startswith(prefix)), None)
        llm = OpenAICompatibleClient(args.base_url, model, timeout=300, reasoning_effort=effort)
        for q in items:
            for c in pools[q["id"]]:
                prompt = LABEL_PROMPT.format(question=q["question"], answer=q["answer"], passage=c.text)
                reply = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=400, json_mode=True)
                labels[q["id"]].setdefault(c.id, []).append(bool(re.search(r'"relevant"\s*:\s*true', reply.text)))
            print(f"{model} {q['id']}: {sum(v[-1] for v in labels[q['id']].values())}/{len(pools[q['id']])}", flush=True)

    pairs = [tuple(v) for q in labels.values() for v in q.values()]
    with open(args.out, "w", encoding="utf-8") as f:
        for q in items:
            lab = labels[q["id"]]
            row = {"id": q["id"], "question": q["question"],
                   "relevant": [cid for cid, v in lab.items() if all(v)],
                   "disputed": [cid for cid, v in lab.items() if any(v) and not all(v)],
                   "pool_size": len(lab), "labellers": args.models}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = {"questions": len(items), "pairs": len(pairs), "kappa": round(cohen_kappa(pairs), 3),
             "agree": sum(a == b for a, b in pairs), "both_relevant": sum(a and b for a, b in pairs),
             f"only_{args.models[0]}": sum(a and not b for a, b in pairs),
             f"only_{args.models[1]}": sum(b and not a for a, b in pairs),
             "seconds": round(time.perf_counter() - t0)}
    Path(args.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
