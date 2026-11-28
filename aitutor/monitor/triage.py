"""Error analysis: pick failure cases, cluster them, rank the clusters, turn them into eval cases."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from datetime import datetime

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

QUESTION_WORDS = {"who", "what", "when", "where", "why", "how", "which", "did", "does", "was", "were", "tell", "explain"}
STOP = set(ENGLISH_STOP_WORDS) | QUESTION_WORDS
SEVERITY = {"thumbs_down": 3.0, "abstained": 2.0, "fallback_web": 2.0, "fallback_model": 1.5, "rephrased": 1.0}


def question_terms(text: str) -> list[str]:
    """Lowercase content words and years of a question (stopwords and question words removed)."""
    return [w for w in re.findall(r"[^\W_]{3,}", text.lower()) if w not in STOP]


def _answers_by_id(events: list[dict]) -> dict[str, dict]:
    return {e["answer_id"]: e for e in events if e.get("type") == "answer"}


def _jaccard(a: str, b: str) -> float:
    sa, sb = set(question_terms(a)), set(question_terms(b))
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0


def implicit_signals(events: list[dict], *, window_s: float = 120.0, min_overlap: float = 0.5) -> dict:
    """Rephrases (same session, similar question soon after) and sessions abandoned right after an abstention."""
    sessions: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        if e.get("type") == "answer" and e.get("session"):
            sessions[e["session"]].append(e)
    rephrased, abandoned = [], []
    for turns in sessions.values():
        turns.sort(key=lambda e: e["ts"])
        for prev, curr in zip(turns, turns[1:]):
            gap = (datetime.fromisoformat(curr["ts"]) - datetime.fromisoformat(prev["ts"])).total_seconds()
            if (curr.get("source") == "corpus" and gap <= window_s
                    and _jaccard(prev["question"], curr["question"]) >= min_overlap):
                rephrased.append(prev["answer_id"])
        if turns[-1].get("abstained"):
            abandoned.append(turns[-1]["answer_id"])
    rephrased += [e["answer_id"] for e in events if e.get("type") == "signal" and e.get("kind") == "rephrase" and e.get("answer_id")]
    return {"rephrased": sorted(set(rephrased)), "abandoned_after_abstention": sorted(set(abandoned))}


def failure_cases(events: list[dict]) -> list[dict]:
    """Answers with a thumbs-down, an abstention, a fallback source or a rephrase, with the reasons attached."""
    answers = _answers_by_id(events)
    reasons: dict[str, set[str]] = defaultdict(set)
    comments: dict[str, str] = {}
    for e in events:
        if e.get("type") == "feedback" and e.get("answer_id") in answers and e.get("rating", 0) <= 0:
            reasons[e["answer_id"]].add("thumbs_down")
            if e.get("comment"):
                comments[e["answer_id"]] = e["comment"]
    for aid, a in answers.items():
        if a.get("abstained"):
            reasons[aid].add("abstained")
        if a.get("source") in ("web", "model"):
            reasons[aid].add(f"fallback_{a['source']}")
    for aid in implicit_signals(events)["rephrased"]:
        if aid in answers:
            reasons[aid].add("rephrased")
    out = []
    for aid, rs in reasons.items():
        a = answers[aid]
        out.append({
            "answer_id": aid,
            "ts": a.get("ts"),
            "question": a.get("question", ""),
            "answer": a.get("answer"),
            "source": a.get("source"),
            "level": a.get("level"),
            "corpus_version": a.get("corpus_version"),
            "reasons": sorted(rs),
            "severity": max(SEVERITY.get(r, 1.0) for r in rs),
            "comment": comments.get(aid),
        })
    return sorted(out, key=lambda f: (-f["severity"], f["ts"] or ""))


def _fit(questions: list[str], n_clusters: int) -> tuple[TfidfVectorizer, np.ndarray, KMeans]:
    vec = TfidfVectorizer(tokenizer=question_terms, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform(questions)
    k = max(1, min(n_clusters, X.shape[0], len(set(questions))))
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    return vec, X, km


def assign_topics(questions: list[str], n_topics: int = 8) -> list[int]:
    """Topic id per question from TF-IDF + KMeans (used by the drift report)."""
    if not questions:
        return []
    return [int(x) for x in _fit(questions, n_topics)[2].labels_]


def cluster_questions(questions: list[str], n_clusters: int = 8) -> list[dict]:
    """Group similar questions; each cluster has its top terms, a central example and its members."""
    if not questions:
        return []
    vec, X, km = _fit(questions, n_clusters)
    terms = vec.get_feature_names_out()
    dists = km.transform(X)
    clusters = []
    for c in range(km.n_clusters):
        idx = np.flatnonzero(km.labels_ == c)
        top = km.cluster_centers_[c].argsort()[::-1][:5]
        clusters.append({
            "cluster": c,
            "size": int(len(idx)),
            "terms": [terms[i] for i in top if km.cluster_centers_[c][i] > 0],
            "example": questions[int(idx[dists[idx, c].argmin()])],
            "questions": [questions[i] for i in idx],
        })
    return sorted(clusters, key=lambda c: -c["size"])


def prioritize(failures: list[dict], n_clusters: int = 8) -> list[dict]:
    """Rank failure clusters by frequency x mean severity: the impact-times-frequency table."""
    if not failures:
        return []
    clusters = cluster_questions([f["question"] for f in failures], n_clusters)
    by_q = defaultdict(list)
    for f in failures:
        by_q[f["question"]].append(f)
    rows = []
    for c in clusters:
        members = [f for q in dict.fromkeys(c["questions"]) for f in by_q[q]]
        impact = float(np.mean([f["severity"] for f in members]))
        reasons = sorted({r for f in members for r in f["reasons"]})
        rows.append({**c, "frequency": c["size"], "impact": round(impact, 2),
                     "priority": round(c["size"] * impact, 2), "reasons": reasons})
    return sorted(rows, key=lambda r: -r["priority"])


def _guess_type(question: str) -> str:
    q = question.lower().strip()
    if q.startswith("when") or "what year" in q:
        return "date"
    if q.startswith("who"):
        return "who"
    if q.startswith("why"):
        return "why"
    if any(w in q for w in ("compare", "difference", " versus ", " vs ")):
        return "compare"
    return "fact"


def to_eval_cases(failures: list[dict]) -> list[dict]:
    """Eval-set rows (Chapter 1 format) with ``answer`` and ``sources`` left empty for a human to fill in."""
    seen, rows = set(), []
    for f in failures:
        norm = " ".join(f["question"].lower().split())
        if not norm or norm in seen:
            continue
        seen.add(norm)
        rows.append({
            "id": "mon-" + hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8],
            "question": f["question"],
            "answer": "",
            "sources": [],
            "type": _guess_type(f["question"]),
            "level": f.get("level") or "intermediate",
            "meta": {"origin": "monitoring", "reasons": f["reasons"], "answer_id": f["answer_id"],
                     "corpus_version": f.get("corpus_version"), "needs_review": True},
        })
    return rows
