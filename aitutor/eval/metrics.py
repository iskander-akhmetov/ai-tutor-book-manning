"""Answer-level metrics written from scratch so every number can be explained line by line."""
from __future__ import annotations

import re
from collections import Counter
from urllib.parse import unquote

from ..types import Answer, Citation

_WORD = re.compile(r"\w+", re.UNICODE)
_MARKER = re.compile(r"\[\d+(?:\s*[,;]\s*\d+)*\]")
_ARTICLES = {"a", "an", "the"}


def tokens(text: str, drop_articles: bool = False) -> list[str]:
    """Lowercased word tokens; citation markers and punctuation are dropped, Cyrillic and digits kept."""
    toks = _WORD.findall(_MARKER.sub(" ", text).lower())
    return [t for t in toks if t not in _ARTICLES] if drop_articles else toks


def _lcs_length(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0]
        for j, y in enumerate(b, start=1):
            curr.append(prev[j - 1] + 1 if x == y else max(prev[j], curr[j - 1]))
        prev = curr
    return prev[-1]


def rouge_l_prf(prediction: str, reference: str) -> tuple[float, float, float]:
    """ROUGE-L precision, recall and F1 from the longest common subsequence of tokens."""
    p_toks, r_toks = tokens(prediction), tokens(reference)
    if not p_toks or not r_toks:
        return 0.0, 0.0, 0.0
    lcs = _lcs_length(p_toks, r_toks)
    if lcs == 0:
        return 0.0, 0.0, 0.0
    precision, recall = lcs / len(p_toks), lcs / len(r_toks)
    return precision, recall, 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, reference: str) -> float:
    return rouge_l_prf(prediction, reference)[2]


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style bag-of-tokens F1 (lowercase, no punctuation, no articles)."""
    p_toks, r_toks = tokens(prediction, True), tokens(reference, True)
    if not p_toks or not r_toks:
        return float(p_toks == r_toks)
    common = sum((Counter(p_toks) & Counter(r_toks)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p_toks), common / len(r_toks)
    return 2 * precision * recall / (precision + recall)


def token_recall(prediction: str, reference: str) -> float:
    """Share of reference tokens found in the prediction; fairer than F1 for long tutor answers."""
    p_toks, r_toks = tokens(prediction, True), tokens(reference, True)
    if not r_toks:
        return 0.0
    return sum((Counter(p_toks) & Counter(r_toks)).values()) / len(r_toks)


def source_key(s: str) -> str:
    """Normalise a source name so "Wikipedia: Hadrian's Wall", its URL and its title compare equal."""
    s = unquote(s).strip().lower()
    if s.startswith("http"):
        s = s.rstrip("/").rsplit("/", 1)[-1].replace("_", " ")
    s = re.sub(r"^(wikipedia|gibbon)\s*[:,]\s*", "", s)
    s = re.sub(r"\s*[,;\u2014\u2013-]?\s*\b(ch|chapter|vol|volume)\b\.?\s*[\divxlc]+\b.*$", "", s)
    return re.sub(r"\s+", " ", s).strip(" .,;")


def citation_keys(c: Citation) -> set[str]:
    """Identifiers a gold ``sources`` entry may use: chunk id, document title or URL."""
    return {source_key(k) for k in (c.chunk_id, c.source, c.url) if k}


def citation_precision(answer: Answer, relevant_chunk_ids: set[str]) -> float:
    """Share of citations pointing at a relevant source; an uncited answer scores 0."""
    if not answer.citations:
        return 0.0
    relevant = {source_key(r) for r in relevant_chunk_ids}
    hits = sum(1 for c in answer.citations if citation_keys(c) & relevant)
    return hits / len(answer.citations)


def abstention_accuracy(answers: list[Answer], should_abstain: list[bool]) -> dict[str, float]:
    """Precision, recall and F1 of saying "not in the course materials", plus overall accuracy."""
    if len(answers) != len(should_abstain):
        raise ValueError("answers and should_abstain must have the same length")
    tp = sum(1 for a, s in zip(answers, should_abstain) if a.abstained and s)
    fp = sum(1 for a, s in zip(answers, should_abstain) if a.abstained and not s)
    fn = sum(1 for a, s in zip(answers, should_abstain) if not a.abstained and s)
    tn = len(answers) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else float(fn == 0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(answers) if answers else 0.0,
        "false_abstention_rate": fp / (fp + tn) if fp + tn else 0.0,
    }


def quiz_quality(problems: list[list[str]]) -> dict[str, object]:
    """Summarise per-item problem lists (for example from Chapter 9's ``validate_item``)."""
    counts = Counter(p.split(":")[0].strip() for item in problems for p in item)
    valid = sum(1 for item in problems if not item)
    return {
        "n_items": len(problems),
        "valid_rate": valid / len(problems) if problems else 0.0,
        "top_problems": counts.most_common(5),
    }
