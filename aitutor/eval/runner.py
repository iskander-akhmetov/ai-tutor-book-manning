"""Run an evaluation set through any ``ask`` function and turn the results into a report."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..types import Answer
from .datasets import load_eval_set, should_abstain
from .judge import LLMJudge
from .metrics import abstention_accuracy, citation_precision, rouge_l, source_key, token_f1, token_recall

NAN = float("nan")
QUALITY_METRICS = (
    "token_f1", "token_recall", "rouge_l", "citation_precision", "retrieval_hit",
    "judge_faithful", "judge_relevant", "judge_correct",
)
DEFAULT_THRESHOLDS = {
    "abstention_recall": 0.8,
    "max:false_abstention_rate": 0.15,
    "citation_precision": 0.7,
    "token_recall": 0.5,
    "max:error_rate": 0.0,
}


def _mean(values) -> float:
    vals = [v for v in values if isinstance(v, (int, float)) and not math.isnan(v)]
    return float(np.mean(vals)) if vals else NAN


def _fmt(v) -> str:
    if isinstance(v, float):
        return "n/a" if math.isnan(v) else f"{v:.3f}"
    return str(v)


@dataclass
class EvalReport:
    rows: list[dict]
    summary: dict[str, float]

    def _table(self, key: str) -> list[str]:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in self.rows:
            groups[str(r.get(key))].append(r)
        cols = ("token_recall", "token_f1", "citation_precision", "judge_correct")
        lines = [f"| {key} | n | abstained | " + " | ".join(cols) + " |", "|---" * (len(cols) + 3) + "|"]
        for name, rows in sorted(groups.items()):
            abst = sum(1 for r in rows if r["abstained"])
            vals = " | ".join(_fmt(_mean(r[c] for r in rows)) for c in cols)
            lines.append(f"| {name} | {len(rows)} | {abst} | {vals} |")
        return lines

    def worst(self, n: int = 10) -> list[dict]:
        def badness(r: dict) -> tuple:
            wrong_abstention = r["abstained"] != r["should_abstain"]
            f1 = r["token_f1"] if not math.isnan(r["token_f1"]) else 1.0
            return (bool(r["error"]), wrong_abstention, -f1)
        return sorted(self.rows, key=badness, reverse=True)[:n]

    def to_markdown(self, title: str = "Evaluation report") -> str:
        out = [f"# {title}", "", "| metric | value |", "|---|---|"]
        out += [f"| {k} | {_fmt(v)} |" for k, v in self.summary.items() if "/" not in k]
        out += ["", "## By answer source", "", *self._table("source")]
        out += ["", "## By question type", "", *self._table("type")]
        out += ["", "## Cases to review", "", "| id | type | abstained | token_f1 | answer |", "|---|---|---|---|---|"]
        for r in self.worst():
            text = (r["error"] or r["answer"]).replace("|", "/").replace("\n", " ")[:90]
            out.append(f"| {r['id']} | {r['type']} | {r['abstained']} | {_fmt(r['token_f1'])} | {text} |")
        return "\n".join(out) + "\n"


def _row(item: dict, answer: Answer | None, latency_ms: float, error: str, judge: LLMJudge | None) -> dict:
    gold = item.get("answer", "")
    sources = set(item.get("sources", []))
    row = {
        "id": item["id"], "type": item["type"], "level": item.get("level", "intermediate"),
        "question": item["question"], "should_abstain": should_abstain(item),
        "abstained": bool(answer and answer.abstained), "source": answer.source if answer else "error",
        "answer": answer.text if answer else "", "latency_ms": latency_ms, "error": error,
        **{m: NAN for m in QUALITY_METRICS},
    }
    if answer is None or answer.abstained or (row["should_abstain"] and answer.source == "corpus"):
        return row
    if gold:
        row.update(token_f1=token_f1(answer.text, gold), token_recall=token_recall(answer.text, gold),
                   rouge_l=rouge_l(answer.text, gold))
    if sources and answer.source in ("corpus", "web"):
        row["citation_precision"] = citation_precision(answer, sources)
    if sources and answer.passages:
        wanted = {source_key(s) for s in sources}
        row["retrieval_hit"] = float(any(
            {source_key(k) for k in (p.chunk.id, p.chunk.source, p.chunk.url) if k} & wanted
            for p in answer.passages))
    if judge is not None:
        j = judge.judge(item["question"], answer, gold or None)
        row.update(judge_faithful=j.faithful, judge_relevant=j.relevant, judge_correct=j.correct)
    return row


def run_suite(ask: Callable[[str], Answer], eval_set: list[dict], judge: LLMJudge | None = None,
              by_source: bool = True) -> EvalReport:
    """Ask every question, score each answer, and aggregate overall and per answer source."""
    rows = []
    for item in eval_set:
        t0 = time.perf_counter()
        try:
            answer, error = ask(item["question"]), ""
        except Exception as e:  # one broken question must not hide the other forty-nine
            answer, error = None, f"{type(e).__name__}: {e}"
        latency = answer.latency_ms if answer and answer.latency_ms else (time.perf_counter() - t0) * 1000
        rows.append(_row(item, answer, latency, error, judge))
    return EvalReport(rows=rows, summary=summarize(rows, by_source=by_source))


def summarize(rows: list[dict], by_source: bool = True) -> dict[str, float]:
    ok = [r for r in rows if not r["error"]]
    grounded = [r for r in ok if r["source"] == "corpus"]
    proxies = [Answer(text="", source="corpus", abstained=r["abstained"]) for r in grounded]
    abst = abstention_accuracy(proxies, [r["should_abstain"] for r in grounded]) if grounded else {}
    latencies = [r["latency_ms"] for r in ok]
    summary: dict[str, float] = {
        "n": float(len(rows)),
        "error_rate": (len(rows) - len(ok)) / len(rows) if rows else 0.0,
        **{f"abstention_{k}": abst.get(k, NAN) for k in ("precision", "recall", "f1", "accuracy")},
        "false_abstention_rate": abst.get("false_abstention_rate", NAN),
        **{m: _mean(r[m] for r in ok) for m in QUALITY_METRICS},
        "latency_ms_p50": float(np.percentile(latencies, 50)) if latencies else NAN,
        "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else NAN,
    }
    if by_source:
        for src in sorted({r["source"] for r in ok}):
            group = [r for r in ok if r["source"] == src]
            summary[f"{src}/n"] = float(len(group))
            summary[f"{src}/abstained"] = float(sum(r["abstained"] for r in group))
            for m in QUALITY_METRICS:
                summary[f"{src}/{m}"] = _mean(r[m] for r in group)
    return summary


def check_thresholds(report: EvalReport, thresholds: dict[str, float]) -> list[str]:
    """Plain keys are lower bounds, ``max:`` keys are upper bounds; returns human-readable failures."""
    failures = []
    for key, bound in thresholds.items():
        upper = key.startswith("max:")
        metric = key[4:] if upper else key
        value = report.summary.get(metric, NAN)
        if math.isnan(value):
            failures.append(f"{metric}: missing (no rows produced this metric)")
        elif upper and value > bound:
            failures.append(f"{metric}: {value:.3f} > max {bound:.3f}")
        elif not upper and value < bound:
            failures.append(f"{metric}: {value:.3f} < min {bound:.3f}")
    return failures


def thresholds_for_source(source: str) -> dict[str, float]:
    """Abstention gates apply only to grounded answers; citation gates not to model-knowledge answers."""
    drop = () if source == "corpus" else ("abstention",) if source == "web" else ("abstention", "citation")
    return {k: v for k, v in DEFAULT_THRESHOLDS.items() if not any(d in k for d in drop)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the tutor on an evaluation set and gate on thresholds.")
    ap.add_argument("--eval-set", default="eval_sets/rome_en.jsonl")
    ap.add_argument("--chunks", default="data/chunks_rome_en.jsonl")
    ap.add_argument("--source", default="corpus", choices=["corpus", "model", "web"])
    ap.add_argument("--judge", action="store_true", help="also score answers with the LLM judge")
    ap.add_argument("--thresholds", help="JSON file; defaults to DEFAULT_THRESHOLDS")
    ap.add_argument("--out", default="reports/eval.md")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)

    from ..llm import get_client
    from ..pipeline import Tutor

    llm = None if args.offline else get_client()
    tutor = Tutor.from_chunks_file(args.chunks, llm, offline=args.offline)
    judge = LLMJudge(llm) if args.judge and llm is not None else None
    report = run_suite(lambda q: tutor.ask(q, source=args.source), load_eval_set(args.eval_set), judge)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(report.to_markdown(f"Evaluation report ({args.source})"), encoding="utf-8")
    if args.thresholds:
        thresholds = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
    else:
        thresholds = thresholds_for_source(args.source)
    failures = check_thresholds(report, thresholds)
    print("\n".join(failures) or "all thresholds passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
