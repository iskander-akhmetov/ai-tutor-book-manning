"""End-to-end evaluation of the full tutor: real embedder, real reranker, real local models, full corpus.

Every model answers all questions of the evaluation set from the course materials. A judge model from a
different family scores faithfulness, relevance and correctness. Results go to reports/e2e/.

    python scripts/run_e2e_eval.py --models gemma3:4b qwen3:8b gpt-oss:20b
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aitutor.eval.datasets import load_eval_set, should_abstain  # noqa: E402
from aitutor.eval.judge import LLMJudge  # noqa: E402
from aitutor.eval.metrics import source_key  # noqa: E402
from aitutor.ingest.store import load_chunks  # noqa: E402
from aitutor.llm import OpenAICompatibleClient  # noqa: E402
from aitutor.pipeline import Tutor  # noqa: E402
from aitutor.retrieve.bm25 import BM25Retriever  # noqa: E402
from aitutor.retrieve.dense import DenseRetriever, Embedder  # noqa: E402
from aitutor.retrieve.hybrid import HybridRetriever  # noqa: E402
from aitutor.retrieve.rerank import CrossEncoderReranker  # noqa: E402

# reasoning models spend completion tokens on a hidden trace before the answer
MODEL_OPTIONS = {
    "gpt-oss:20b": {"reasoning_effort": "low", "max_tokens": 1500},
    "qwen3:8b": {"max_tokens": 4000},
    "qwen3:30b": {"max_tokens": 4000},
    # same weights with num_ctx 8192: the 32k default context does not fit next to the embedder on a 24 GB GPU
    "qwen3:30b-8k": {"max_tokens": 4000},
}
JUDGES = {"gpt-oss": "gemma3:27b"}  # family prefix -> judge; everything else is judged by DEFAULT_JUDGE
DEFAULT_JUDGE = "gpt-oss:20b"


def client(model: str, base_url: str) -> OpenAICompatibleClient:
    opts = MODEL_OPTIONS.get(model, {})
    return OpenAICompatibleClient(base_url, model, timeout=600, reasoning_effort=opts.get("reasoning_effort"))


def judge_for(model: str) -> str:
    return next((j for prefix, j in JUDGES.items() if model.startswith(prefix)), DEFAULT_JUDGE)


def mean(xs) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return statistics.fmean(xs) if xs else float("nan")


def cited_ok(cit, relevant_ids: set[str], gold_sources: set[str]) -> bool:
    return cit.chunk_id in relevant_ids or source_key(cit.source or "") in gold_sources


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--chunks", default="data/chunks_rome_en.jsonl")
    ap.add_argument("--eval-set", default="eval_sets/rome_en.jsonl")
    ap.add_argument("--qrels", default="eval_sets/rome_en_qrels.jsonl")
    ap.add_argument("--index", default="data/index/e5_rome")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--out", default="reports/e2e")
    ap.add_argument("--limit", type=int, default=0, help="smoke test on this many questions")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(args.chunks)
    items = load_eval_set(args.eval_set)
    qrel_rows = [json.loads(l) for l in open(args.qrels, encoding="utf-8")]
    qrels = {r["id"]: set(r["relevant"]) for r in qrel_rows}
    qrels_lenient = {r["id"]: set(r["relevant"]) | set(r.get("disputed", [])) for r in qrel_rows}
    if args.limit:
        items = items[: args.limit // 2] + [i for i in items if should_abstain(i)][: args.limit - args.limit // 2]
    embedder = Embedder(device="cuda")
    bm25 = BM25Retriever(chunks)
    dense = DenseRetriever.load(args.index, chunks, embedder=embedder)
    retriever = HybridRetriever([bm25, dense])
    reranker = CrossEncoderReranker(device="cuda")

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    for model in args.models:
        llm = client(model, args.base_url)
        tutor = Tutor(chunks, llm, retriever, reranker=reranker)
        tutor.generator.max_tokens = MODEL_OPTIONS.get(model, {}).get("max_tokens", 700)
        tutor.ask("Warm-up: who was Augustus?")
        rows, answers = [], []
        for item in items:
            ans = tutor.ask(item["question"])
            answers.append(ans)
            rel = qrels.get(item["id"], set())
            gold_src = {source_key(s) for s in item.get("sources", []) if s.startswith("Wikipedia:")}
            rows.append({
                "id": item["id"], "type": item["type"], "should_abstain": should_abstain(item),
                "abstained": ans.abstained, "reason": ans.meta.get("reason"), "error": ans.meta.get("error"),
                "answer": ans.text, "draft": ans.meta.get("draft"), "context": ans.meta.get("context"), "citations": [c.chunk_id for c in ans.citations],
                "citation_precision": (mean(cited_ok(c, rel, gold_src) for c in ans.citations)
                                       if ans.citations and not ans.abstained else None),
                "retrieved_relevant": (any(p.chunk.id in rel for p in ans.passages) if rel else None),
                "retrieved_relevant_lenient": (any(p.chunk.id in qrels_lenient[item["id"]] for p in ans.passages)
                                               if rel else None),
                "latency_ms": ans.latency_ms,
                "prompt_tokens": ans.usage.get("prompt_tokens"), "completion_tokens": ans.usage.get("completion_tokens"),
            })
            print(f"{model} {item['id']}: abstained={ans.abstained} {ans.latency_ms:.0f} ms", flush=True)

        judge_model = judge_for(model)
        judge = LLMJudge(client(judge_model, args.base_url),
                         max_tokens=MODEL_OPTIONS.get(judge_model, {}).get("max_tokens", 300))
        for item, ans, row in zip(items, answers, rows):
            if ans.abstained or row["should_abstain"] or row["error"]:
                continue
            try:
                j = judge.judge(item["question"], ans, item.get("answer") or None)
            except Exception as exc:  # a stuck or crashed judge call must not lose the whole run
                row["judge_error"] = f"{type(exc).__name__}: {exc}"
                continue
            row.update(judge_faithful=j.faithful, judge_relevant=j.relevant, judge_correct=j.correct,
                       judge_rationale=j.rationale)

        in_scope = [r for r in rows if not r["should_abstain"]]
        oos = [r for r in rows if r["should_abstain"]]
        answered = [r for r in in_scope if not r["abstained"]]
        s = {
            "judge": judge_model,
            "answered_in_scope": f"{len(answered)}/{len(in_scope)}",
            "false_abstention_rate": sum(r["abstained"] for r in in_scope) / len(in_scope),
            "oos_abstained": f"{sum(r['abstained'] for r in oos)}/{len(oos)}",
            "citation_precision": mean(r["citation_precision"] for r in answered),
            "faithful": mean(r.get("judge_faithful") for r in answered),
            "correct": mean(r.get("judge_correct") for r in answered),
            "relevant": mean(r.get("judge_relevant") for r in answered),
            "latency_p50_s": statistics.median(r["latency_ms"] for r in rows) / 1000,
            "latency_p95_s": sorted(r["latency_ms"] for r in rows)[int(0.95 * (len(rows) - 1))] / 1000,
            "prompt_tokens_mean": mean(r["prompt_tokens"] for r in rows),
            "completion_tokens_mean": mean(r["completion_tokens"] for r in rows),
            "errors": sum(bool(r["error"]) for r in rows),
            "judge_errors": sum("judge_error" in r for r in rows),
            "abstain_reasons": {k: sum(r["reason"] == k for r in in_scope if r["abstained"])
                                for k in {r["reason"] for r in in_scope if r["abstained"]}},
        }
        summary[model] = s
        safe = model.replace(":", "_").replace("/", "_")
        (out / f"{safe}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({model: s}, indent=2, ensure_ascii=False), flush=True)

    hit = [r for r in rows if r["retrieved_relevant"] is not None]
    retrieval = {"questions_with_labels": len(hit), "k": len(answers[0].passages) if answers else 0,
                 "hit": mean(float(r["retrieved_relevant"]) for r in hit),
                 "hit_lenient": mean(float(r["retrieved_relevant_lenient"]) for r in hit)}
    (out / "retrieval.json").write_text(json.dumps(retrieval, indent=2), encoding="utf-8")
    print(retrieval)
    return 0


if __name__ == "__main__":
    t0 = time.perf_counter()
    code = main()
    print(f"total {time.perf_counter() - t0:.0f} s")
    sys.exit(code)
