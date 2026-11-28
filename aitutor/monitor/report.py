"""Weekly numbers and drift between two periods, computed from JSONL events."""
from __future__ import annotations

from collections import Counter
from datetime import datetime

import numpy as np

from .triage import assign_topics, implicit_signals, question_terms

SOURCES = ("corpus", "model", "web")


def _answers(events: list[dict]) -> list[dict]:
    return [e for e in events if e.get("type") == "answer"]


def _rate(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def _pct(values: list[float], q: float) -> float:
    return round(float(np.percentile(values, q)), 1) if values else 0.0


def top_terms(questions: list[str], k: int = 10) -> list[tuple[str, int]]:
    """Most frequent content words, counted once per question."""
    counts = Counter(t for q in questions for t in dict.fromkeys(question_terms(q)))
    return counts.most_common(k)


def volume_by_day(events: list[dict]) -> dict[str, int]:
    """Answers per calendar day, for seasonality plots."""
    days = Counter(e["ts"][:10] for e in _answers(events))
    return dict(sorted(days.items()))


def weekly_report(events: list[dict]) -> dict:
    """Volume, abstention, fallback usage by source, latency, thumbs-down rate and top unanswered topics."""
    answers = _answers(events)
    feedback = [e for e in events if e.get("type") == "feedback"]
    corpus = [a for a in answers if a.get("source") == "corpus"]
    abstained = [a for a in corpus if a.get("abstained")]
    by_source = Counter(a.get("source") for a in answers)
    latencies = [a["latency_ms"] for a in answers if a.get("latency_ms") is not None]
    unanswered = [a["question"] for a in answers if a.get("abstained") or a.get("source") == "web"]
    implicit = implicit_signals(events)
    ts = sorted(a["ts"] for a in answers)
    return {
        "period": (ts[0], ts[-1]) if ts else (None, None),
        "volume": len(answers),
        "sessions": len({a.get("session") for a in answers if a.get("session")}),
        "abstention_rate": _rate(len(abstained), len(corpus)),
        "by_source": {s: by_source.get(s, 0) for s in SOURCES},
        "fallback_share": {s: _rate(by_source.get(s, 0), len(answers)) for s in SOURCES},
        "fallback_after_abstention": _rate(by_source.get("model", 0) + by_source.get("web", 0), len(abstained)),
        "latency_p50_ms": _pct(latencies, 50),
        "latency_p95_ms": _pct(latencies, 95),
        "latency_p95_by_source": {s: _pct([a["latency_ms"] for a in answers if a.get("source") == s], 95)
                                  for s in SOURCES},
        "feedback_rate": _rate(len(feedback), len(answers)),
        "thumbs_down_rate": _rate(sum(1 for f in feedback if f.get("rating", 0) <= 0), len(feedback)),
        "rephrase_rate": _rate(len(implicit["rephrased"]), len(answers)),
        "abandon_after_abstention": _rate(len(implicit["abandoned_after_abstention"]), len(abstained)),
        "top_unanswered_topics": top_terms(unanswered),
        "by_model": dict(Counter(a.get("model") or "unknown" for a in answers)),
        "by_corpus_version": dict(Counter(a.get("corpus_version") or "unknown" for a in answers)),
    }


def js_divergence(p: np.ndarray | list[float], q: np.ndarray | list[float]) -> float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return round(0.5 * kl(p, m) + 0.5 * kl(q, m), 4)


def drift(prev: list[dict], curr: list[dict], *, n_topics: int = 8, min_count: int = 3,
          alert_js: float = 0.15) -> dict:
    """Topic-distribution shift (Jensen-Shannon over shared KMeans topics) and newly emerging terms."""
    qp = [a["question"] for a in _answers(prev)]
    qc = [a["question"] for a in _answers(curr)]
    if not qp or not qc:
        return {"js_topics": 0.0, "js_sources": 0.0, "new_terms": [], "n_prev": len(qp), "n_curr": len(qc),
                "alert": False}
    labels = assign_topics(qp + qc, n_topics)
    k = max(labels) + 1
    hp = np.bincount(labels[: len(qp)], minlength=k) + 1e-9
    hc = np.bincount(labels[len(qp):], minlength=k) + 1e-9
    sp = Counter(a.get("source") for a in _answers(prev))
    sc = Counter(a.get("source") for a in _answers(curr))
    js_src = js_divergence([sp.get(s, 0) + 1e-9 for s in SOURCES], [sc.get(s, 0) + 1e-9 for s in SOURCES])
    tp = Counter(t for q in qp for t in set(question_terms(q)))
    tc = Counter(t for q in qc for t in set(question_terms(q)))
    new_terms = sorted(((t, n) for t, n in tc.items() if n >= min_count and tp.get(t, 0) == 0),
                       key=lambda x: (-x[1], x[0]))
    js_top = js_divergence(hp, hc)
    return {
        "js_topics": js_top,
        "js_sources": js_src,
        "topic_hist_prev": hp.round().astype(int).tolist(),
        "topic_hist_curr": hc.round().astype(int).tolist(),
        "new_terms": new_terms[:20],
        "n_prev": len(qp),
        "n_curr": len(qc),
        "alert": js_top >= alert_js or len(new_terms) >= 5,
    }


def iso_week(ts: str) -> str:
    """'2026-W41' style key for grouping events by week."""
    y, w, _ = datetime.fromisoformat(ts).isocalendar()
    return f"{y}-W{w:02d}"
