"""End-to-end evaluation of the tutor on the trilingual Kazakh-history corpus (Chapter 15).

The pipeline is the one from the Roman corpus; only the retriever tokenizer (tokenize_ml) and the answer-
language rule (with_language, applied by wrapping the chat client) are multilingual. Relevance is
article-level: a chunk counts if its article is a gold source of the question's group in any language.

    python scripts/run_kz_e2e.py --models gemma3:4b gpt-oss:20b
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aitutor.eval.datasets import load_eval_set, should_abstain  # noqa: E402
from aitutor.eval.judge import LLMJudge  # noqa: E402
from aitutor.generate import strip_references  # noqa: E402
from aitutor.ingest.store import load_chunks  # noqa: E402
from aitutor.llm import OpenAICompatibleClient  # noqa: E402
from aitutor.multilingual.answer_lang import with_language  # noqa: E402
from aitutor.multilingual.lang import detect_language  # noqa: E402
from aitutor.multilingual.stem import tokenize_ml  # noqa: E402
from aitutor.pipeline import Tutor  # noqa: E402
from aitutor.retrieve.bm25 import BM25Retriever  # noqa: E402
from aitutor.retrieve.dense import DenseRetriever, Embedder  # noqa: E402
from aitutor.retrieve.hybrid import HybridRetriever  # noqa: E402
from aitutor.retrieve.rerank import CrossEncoderReranker  # noqa: E402

from run_e2e_eval import MODEL_OPTIONS, client, judge_for  # noqa: E402


class LanguageClient:
    """Chat client that adds the answer-language rule for the current question."""

    def __init__(self, inner, lang: str = "en"):
        self.inner, self.lang, self.model = inner, lang, inner.model

    def chat(self, messages, **kw):
        return self.inner.chat(with_language(messages, self.lang), **kw)


def mean(xs) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return statistics.fmean(xs) if xs else float("nan")


def title(source: str | None) -> str:
    return (source or "").removeprefix("Wikipedia:").strip()


def summarize(rows: list[dict]) -> dict:
    in_scope = [r for r in rows if not r["should_abstain"]]
    oos = [r for r in rows if r["should_abstain"]]
    answered = [r for r in in_scope if not r["abstained"]]
    return {
        "answered_in_scope": f"{len(answered)}/{len(in_scope)}",
        "oos_abstained": f"{sum(r['abstained'] for r in oos)}/{len(oos)}",
        "answer_language_ok": mean(float(r["answer_lang_ok"]) for r in answered),
        "citation_precision": mean(r["citation_precision"] for r in answered),
        "cross_lingual_citations": mean(r["cross_lingual_citations"] for r in answered),
        "faithful": mean(r.get("judge_faithful") for r in answered),
        "correct": mean(r.get("judge_correct") for r in answered),
        "retrieval_hit": mean(float(r["retrieved_relevant"]) for r in in_scope),
        "latency_p50_s": statistics.median(r["latency_ms"] for r in rows) / 1000,
        "prompt_tokens_mean": mean(r["prompt_tokens"] for r in rows),
        "abstain_reasons": {k: sum(r["reason"] == k for r in in_scope if r["abstained"])
                            for k in {r["reason"] for r in in_scope if r["abstained"]}},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--chunks", default="data/chunks_kz.jsonl")
    ap.add_argument("--eval-set", default="eval_sets/kz_trilingual.jsonl")
    ap.add_argument("--index", default="data/index/e5_kz")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--out", default="reports/kz_e2e")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retriever", choices=["balanced", "mixed"], default="balanced")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(args.chunks)
    items = load_eval_set(args.eval_set)
    if args.limit:
        items = items[: args.limit]
    group_sources: dict[str, set[str]] = defaultdict(set)
    for it in items:
        group_sources[it["group"]].update(it.get("sources", []))

    embedder = Embedder(device="cuda")
    if Path(args.index).with_suffix(".npy").exists():
        dense = DenseRetriever.load(args.index, chunks, embedder=embedder)
    else:
        dense = DenseRetriever(chunks, embedder=embedder)
        dense.save(args.index)
    if args.retriever == "mixed":
        retriever = HybridRetriever([BM25Retriever(chunks, tokenizer=tokenize_ml), dense])
    else:  # Listing 15.4: one dense and one BM25 retriever per language, fused by RRF
        retrievers = []
        for lg in ("en", "ru", "kk"):
            idx = [i for i, c in enumerate(chunks) if c.lang == lg]
            cs = [chunks[i] for i in idx]
            retrievers += [DenseRetriever(cs, embedder=embedder, embeddings=dense.embeddings[idx]),
                           BM25Retriever(cs, tokenizer=tokenize_ml)]
        retriever = HybridRetriever(retrievers, k_rrf=60, fetch_k=20)
    reranker = CrossEncoderReranker(device="cuda") if args.rerank else None

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    for model in args.models:
        llm = LanguageClient(client(model, args.base_url))
        tutor = Tutor(chunks, llm, retriever, reranker=reranker)
        tutor.generator.max_tokens = MODEL_OPTIONS.get(model, {}).get("max_tokens", 700)
        tutor.ask("Warm-up: who was Abylai Khan?")
        rows, answers = [], []
        for item in items:
            llm.lang = item["lang"]
            ans = tutor.ask(item["question"])
            answers.append(ans)
            gold = group_sources[item["group"]]
            cited = [tutor.chunks_by_id.get(c.chunk_id) for c in ans.citations]
            rows.append({
                "id": item["id"], "group": item["group"], "lang": item["lang"], "type": item["type"],
                "should_abstain": should_abstain(item), "abstained": ans.abstained,
                "reason": ans.meta.get("reason"), "answer": ans.text, "draft": ans.meta.get("draft"),
                "context": ans.meta.get("context"),
                "cited": [f"{c.lang}:{title(c.source)}" for c in cited if c],
                "answer_lang": detect_language(strip_references(ans.text)) if not ans.abstained else None,
                "answer_lang_ok": (detect_language(strip_references(ans.text)) == item["lang"]
                                   if not ans.abstained else None),
                "citation_precision": (mean(float(title(c.source) in gold) for c in cited if c)
                                       if cited and not ans.abstained else None),
                "cross_lingual_citations": (mean(float(c.lang != item["lang"]) for c in cited if c)
                                            if cited and not ans.abstained else None),
                "retrieved_relevant": any(title(p.chunk.source) in gold for p in ans.passages),
                "retrieved_langs": sorted({p.chunk.lang for p in ans.passages}),
                "latency_ms": ans.latency_ms,
                "prompt_tokens": ans.usage.get("prompt_tokens"),
                "completion_tokens": ans.usage.get("completion_tokens"),
            })
            print(f"{model} {item['id']}: abstained={ans.abstained} lang={rows[-1]['answer_lang']}", flush=True)

        judge_model = judge_for(model)
        judge = LLMJudge(client(judge_model, args.base_url),
                         max_tokens=MODEL_OPTIONS.get(judge_model, {}).get("max_tokens", 300))
        for item, ans, row in zip(items, answers, rows):
            if ans.abstained or row["should_abstain"]:
                continue
            try:
                j = judge.judge(item["question"], ans, item.get("answer") or None)
            except Exception as exc:
                row["judge_error"] = f"{type(exc).__name__}: {exc}"
                continue
            row.update(judge_faithful=j.faithful, judge_correct=j.correct, judge_rationale=j.rationale)

        by_lang = {lang: summarize([r for r in rows if r["lang"] == lang]) for lang in ("en", "ru", "kk")}
        groups = defaultdict(list)
        for r in rows:
            if not r["should_abstain"]:
                groups[r["group"]].append(r)
        consistent = sum(all(not r["abstained"] and (r.get("judge_correct") or 0) >= 0.5 for r in g)
                         for g in groups.values())
        key = f"{model} {args.retriever}{'' if args.rerank else ' no-rerank'}"
        summary[key] = {"judge": judge_model, "all": summarize(rows), "by_lang": by_lang,
                        "groups_correct_in_all_three": f"{consistent}/{len(groups)}"}
        safe = key.replace(":", "_").replace("/", "_").replace(" ", "_")
        (out / f"{safe}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                           encoding="utf-8")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({key: summary[key]}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    t0 = time.perf_counter()
    code = main()
    print(f"total {time.perf_counter() - t0:.0f} s")
    sys.exit(code)
