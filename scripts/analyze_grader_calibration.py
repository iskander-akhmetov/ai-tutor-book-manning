"""Second-pass analysis of reports/grader/graded_answers.jsonl (Chapter 9).

Per-criterion means, accuracy-only agreement, held-out linear calibration, and the answers whose
intended level all graders reject (candidate label errors to read by hand).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import fmean, median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aitutor.tutor.grader import agreement, apply_calibration, fit_calibration, quadratic_weighted_kappa  # noqa: E402

rows = [json.loads(l) for l in open("reports/grader/graded_answers.jsonl", encoding="utf-8")]
graders = list(rows[0]["grades"])
levels = ["correct", "partial", "vague", "wrong"]
target = [r["target"] for r in rows]
report: dict = {"graders": graders}

report["criterion_means"] = {
    g: {crit: {lv: round(fmean(r["grades"][g]["per"].get(crit, 0) for r in rows if r["level"] == lv), 2)
               for lv in levels}
        for crit in ("accuracy", "completeness", "causal_link", "evidence")
        if any(crit in r["grades"][g]["per"] for r in rows)}
    for g in graders}

acc = {g: [int(round(r["grades"][g]["per"].get("accuracy", 0))) for r in rows] for g in graders}
report["accuracy_pairwise_qwk"] = {f"{a} vs {b}": round(quadratic_weighted_kappa(acc[a], acc[b]), 3)
                                   for i, a in enumerate(graders) for b in graders[i + 1:]}
ev = {g: [int(round(r["grades"][g]["per"].get("evidence", 0))) for r in rows] for g in graders}
report["evidence_rate"] = {g: round(fmean(ev[g]), 2) for g in graders}

items = sorted({r["item"] for r in rows})
cal_items = set(items[::2])
cal = [i for i, r in enumerate(rows) if r["item"] in cal_items]
test = [i for i, r in enumerate(rows) if r["item"] not in cal_items]
report["calibration"] = {}
for g in graders:
    s = [r["grades"][g]["score"] for r in rows]
    slope, intercept = fit_calibration([s[i] for i in cal], [target[i] for i in cal])
    before = agreement([s[i] for i in test], [target[i] for i in test])
    after = agreement(apply_calibration([s[i] for i in test], slope, intercept, max_score=4),
                      [target[i] for i in test])
    report["calibration"][g] = {"slope": round(slope, 2), "intercept": round(intercept, 2),
                                "mae": [round(before["mae"], 2), round(after["mae"], 2)],
                                "qwk": [round(before["qwk"], 3), round(after["qwk"], 3)]}

suspect = []
for r in rows:
    scores = [r["grades"][g]["score"] for g in graders]
    if all(abs(x - r["target"]) >= 2 for x in scores):
        suspect.append({"item": r["item"], "level": r["level"], "scores": scores,
                        "median": median(scores), "answer": r["answer"]})
report["all_graders_reject_level"] = suspect

out = Path("reports/grader/analysis.json")
out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "criterion_means"}, indent=2, ensure_ascii=False))
