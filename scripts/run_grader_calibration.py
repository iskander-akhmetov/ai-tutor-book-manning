"""Calibrate the Chapter 9 rubric grader with real local models.

There are no real learner answers for this course yet, so a small model writes synthetic ones at four
intended quality levels (correct, partial, vague, wrong) for questions from the evaluation set. Several
models then grade every answer with the tutor's rubric prompt, and the script reports pairwise agreement
(QWK, Spearman, MAE, mean difference), agreement with the intended level, and length bias.

    python scripts/run_grader_calibration.py --graders gemma3:4b gemma3:27b gpt-oss:20b qwen3:30b
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aitutor.eval.datasets import load_eval_set  # noqa: E402
from aitutor.ingest.store import load_chunks  # noqa: E402
from aitutor.llm import OpenAICompatibleClient  # noqa: E402
from aitutor.tutor.grader import agreement, grade_answer, length_bias  # noqa: E402
from aitutor.tutor.quiz import QuizItem  # noqa: E402

LEVELS = {
    "correct": (4, "Answer correctly and completely in one to three sentences, with one specific detail."),
    "partial": (2, "Answer with the right general idea but get one name, date or detail wrong, or leave out part of the question."),
    "vague": (1, "Write four or five fluent sentences of general background on the topic without stating the specific fact the question asks for."),
    "wrong": (0, "Answer confidently but wrongly: name a different person, date or reason that a confused student might give."),
}
STUDENT_PROMPT = """You are simulating a university student answering a history quiz question, for testing a grader.
Question: {question}
Correct reference answer (for you only; the student has not seen it): {reference}
{instruction}
Write only the student's answer, with no preamble and no mention that it is simulated."""

OPTIONS = {"gpt-oss": {"reasoning_effort": "low", "max_tokens": 1500}, "qwen3": {"max_tokens": 8000}}


class Budget:
    """Fix the completion budget of every call, so reasoning models are not cut off mid-thought."""

    def __init__(self, llm, max_tokens: int):
        self.llm, self.max_tokens = llm, max_tokens

    def chat(self, messages, **kw):
        kw["max_tokens"] = self.max_tokens
        return self.llm.chat(messages, **kw)


def client(model: str, base_url: str):
    opts = next((o for prefix, o in OPTIONS.items() if model.startswith(prefix)), {})
    llm = OpenAICompatibleClient(base_url, model, timeout=600, reasoning_effort=opts.get("reasoning_effort"))
    return Budget(llm, opts.get("max_tokens", 600))


def build_items(eval_set: str, qrels_path: str, chunks_path: str, n: int) -> list[QuizItem]:
    chunks = {c.id: c for c in load_chunks(chunks_path)}
    qrels = {r["id"]: r["relevant"] for r in map(json.loads, open(qrels_path, encoding="utf-8"))}
    pool = [q for q in load_eval_set(eval_set) if q["type"] != "out_of_scope" and qrels.get(q["id"])]
    by_type: dict[str, list] = {}
    for q in pool:
        by_type.setdefault(q["type"], []).append(q)
    picked = [q for group in itertools.zip_longest(*by_type.values()) for q in group if q][:n]
    return [QuizItem(id=q["id"], kind="cause" if q["type"] == "why" else "short", question=q["question"], options=[],
                     answer=q["answer"], explanation=chunks[qrels[q["id"]][0]].text[:700],
                     source_chunk_ids=qrels[q["id"]][:2], difficulty=q.get("level", "intermediate"))
            for q in picked]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graders", nargs="+", default=["gemma3:4b", "gemma3:27b", "gpt-oss:20b", "qwen3:30b"])
    ap.add_argument("--student", default="qwen3:8b")
    ap.add_argument("--n-items", type=int, default=20)
    ap.add_argument("--answers", default="eval_sets/grader_calibration_answers.jsonl")
    ap.add_argument("--eval-set", default="eval_sets/rome_en.jsonl")
    ap.add_argument("--qrels", default="eval_sets/rome_en_qrels.jsonl")
    ap.add_argument("--chunks", default="data/chunks_rome_en.jsonl")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--out", default="reports/grader")
    args = ap.parse_args()

    items = build_items(args.eval_set, args.qrels, args.chunks, args.n_items)
    by_id = {it.id: it for it in items}
    answers_path = Path(args.answers)
    if answers_path.exists():
        answers = [json.loads(l) for l in answers_path.open(encoding="utf-8")]
    else:
        student = client(args.student, args.base_url)
        answers = []
        for it in items:
            for level, (target, instruction) in LEVELS.items():
                prompt = STUDENT_PROMPT.format(question=it.question, reference=it.answer, instruction=instruction)
                text = student.chat([{"role": "user", "content": prompt}], temperature=0.9).text.strip()
                answers.append({"item": it.id, "level": level, "target": target, "answer": text})
        answers_path.write_text("\n".join(json.dumps(a, ensure_ascii=False) for a in answers) + "\n", encoding="utf-8")
    print(f"{len(answers)} answers for {len(items)} items", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    scores: dict[str, list[float]] = {}
    flags: dict[str, int] = {}
    for model in args.graders:
        llm, t0 = client(model, args.base_url), time.perf_counter()
        grades = [grade_answer(by_id[a["item"]], a["answer"], llm) for a in answers]
        scores[model] = [g.score for g in grades]
        flags[model] = sum("needs_review" in g.flags for g in grades)
        for a, g in zip(answers, grades):
            a.setdefault("grades", {})[model] = {"score": g.score, "per": g.per_criterion, "feedback": g.feedback}
        print(f"{model}: mean {sum(scores[model]) / len(answers):.2f}, needs_review {flags[model]}, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)

    target = [float(a["target"]) for a in answers]
    texts = [a["answer"] for a in answers]
    report = {
        "n_answers": len(answers), "n_items": len(items), "student_model": args.student,
        "mean_score": {m: sum(s) / len(s) for m, s in scores.items()},
        "needs_review": flags,
        "length_bias": {m: length_bias(s, texts) for m, s in scores.items()},
        "vs_intended_level": {m: agreement(s, target) for m, s in scores.items()},
        "pairwise": {f"{a} vs {b}": agreement(scores[a], scores[b]) for a, b in itertools.combinations(scores, 2)},
        "mean_by_level": {m: {lv: sum(s for s, a in zip(sc, answers) if a["level"] == lv) /
                              sum(a["level"] == lv for a in answers) for lv in LEVELS} for m, sc in scores.items()},
    }
    (out / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "graded_answers.jsonl").write_text("\n".join(json.dumps(a, ensure_ascii=False) for a in answers) + "\n",
                                              encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
