"""Second-stage reranking: score (query, passage) pairs jointly and reorder the candidates."""
from __future__ import annotations

import math
import re
import time
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np

from ..config import get_settings
from ..types import Passage

_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)
_STOP = frozenset(
    "a an and are as at be by did do does for from had has have he her his how in is it its "
    "of on or she that the their they this to was were what when where which who whom why "
    "with tell me about explain".split()
)


@lru_cache(maxsize=1)
def _stemmer() -> Any:
    try:
        import snowballstemmer
    except ImportError:
        return None
    return snowballstemmer.stemmer("english")


def _stem(word: str) -> str:
    s = _stemmer()
    return s.stemWord(word) if s else word


def _terms(text: str) -> list[str]:
    words = [w.lower().removesuffix("'s") for w in _WORD.findall(text)]
    return [_stem(w) for w in words if w not in _STOP]


def _reorder(passages: list[Passage], scores: np.ndarray, top_k: int, name: str) -> list[Passage]:
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [
        replace(passages[i], score=float(scores[i]), rank=r, retriever=f"{passages[i].retriever}>{name}")
        for r, i in enumerate(order, start=1)
    ]


class CrossEncoderReranker:
    """Rerank with a cross-encoder (default ``Settings().rerank_model``, e.g. bge-reranker-v2-m3).

    The model is loaded on the first call, so constructing the object is free.
    ``max_candidates`` caps how many pairs are scored, which bounds latency.
    """

    def __init__(
        self,
        model_name: str | None = None,
        *,
        max_candidates: int = 30,
        batch_size: int = 16,
        max_length: int = 512,
        device: str | None = None,
    ):
        self.model_name = model_name or get_settings().rerank_model
        self.max_candidates = max_candidates
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self._model: Any = None
        self.last_latency_ms = 0.0

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length, device=self.device)
        return self._model

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        model = self._load()
        pairs = [(query, t) for t in texts]
        return np.asarray(model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False), dtype=float)

    def rerank(self, query: str, passages: list[Passage], top_k: int = 5) -> list[Passage]:
        t0 = time.perf_counter()
        pool = passages[: self.max_candidates]
        scores = self.score(query, [p.chunk.text for p in pool])
        out = _reorder(pool, scores, top_k, "ce")
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return out


class LexicalOverlapReranker:
    """Dependency-free reranker: IDF-weighted query-term coverage plus a bigram bonus.

    IDF is computed over the candidate list itself, so terms that appear in every
    candidate (``Rome``, ``emperor``) count for little and rare ones decide the order.
    """

    def __init__(self, bigram_bonus: float = 0.3, first_stage_weight: float = 0.05):
        self.bigram_bonus = bigram_bonus
        self.first_stage_weight = first_stage_weight
        self.last_latency_ms = 0.0

    def score(self, query: str, texts: list[str], prior: list[float] | None = None) -> np.ndarray:
        q = list(dict.fromkeys(_terms(query)))
        docs = [_terms(t) for t in texts]
        if not q or not docs:
            return np.zeros(len(texts))
        sets = [set(d) for d in docs]
        n = len(docs)
        idf = {t: math.log(1 + (n + 1) / (1 + sum(t in s for s in sets))) for t in q}
        total = sum(idf.values())
        q_bigrams = set(zip(q, q[1:]))
        scores = np.zeros(n)
        for i, (d, s) in enumerate(zip(docs, sets)):
            coverage = sum(idf[t] for t in q if t in s) / total
            bigram = len(q_bigrams & set(zip(d, d[1:]))) / len(q_bigrams) if q_bigrams else 0.0
            scores[i] = coverage + self.bigram_bonus * bigram
        if prior is not None and len(prior) == n:
            p = np.asarray(prior, dtype=float)
            span = p.max() - p.min()
            scores += self.first_stage_weight * ((p - p.min()) / span if span > 0 else 0.0)
        return scores

    def rerank(self, query: str, passages: list[Passage], top_k: int = 5) -> list[Passage]:
        t0 = time.perf_counter()
        scores = self.score(query, [p.chunk.text for p in passages], [p.score for p in passages])
        out = _reorder(passages, scores, top_k, "lex")
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return out
