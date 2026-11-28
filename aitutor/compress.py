"""Query-focused extractive compression of retrieved passages.

The tutor never sends raw chunks to the model. It keeps only the sentences that
answer the question, under a word budget, and remembers which chunk every
sentence came from so the answer can cite it.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

import numpy as np

from .llm import LLMClient
from .types import Chunk, Passage

Embed = Callable[[list[str]], np.ndarray]

_PUNKT_LANG = {"en": "english", "ru": "russian", "de": "german", "fr": "french"}
_SNOWBALL_LANG = {"en": "english", "ru": "russian", "de": "german", "fr": "french"}
_NLTK_STOP_LANG = {"en": "english", "ru": "russian", "kk": "kazakh", "de": "german", "fr": "french"}
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "st", "mt", "vol", "vols", "ch", "chap", "p", "pp", "cf",
    "e.g", "i.e", "etc", "ca", "c", "fl", "no", "ed", "eds", "trans", "viz", "vs",
}
_FALLBACK_STOPWORDS = frozenset(
    "a an and are as at be been but by did do does for from had has have he her his how i if in "
    "into is it its may me my no not of on or our she so such than that the their them then there "
    "these they this those to was we were what when where which while who whom why will with you".split()
)
_BOUNDARY = re.compile(r"(?<=[.!?])[\"'\u201d\u2019)\]]*\s+(?=[\"'\u201c\u2018(\[]?[A-Z0-9\u0400-\u04FF])")
_WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)?", re.UNICODE)


@dataclass
class CompressedContext:
    """Selected sentences with the chunk each one came from, in reading order."""

    sentences: list[tuple[str, str]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def render(self, chunks_by_id: dict[str, Chunk]) -> str:
        lines = []
        for i, (sentence, chunk_id) in enumerate(self.sentences, 1):
            lines.append(f"[{i}] ({source_label(chunks_by_id.get(chunk_id), chunk_id)}) {sentence}")
        return "\n".join(lines)

    @property
    def n_words(self) -> int:
        return sum(len(s.split()) for s, _ in self.sentences)

    @property
    def chunk_ids(self) -> list[str]:
        return list(dict.fromkeys(cid for _, cid in self.sentences))


def source_label(chunk: Chunk | None, fallback: str = "?") -> str:
    """Human-readable provenance such as ``Gibbon, Decline and Fall, p. 12``."""
    if chunk is None:
        return fallback
    label = chunk.source or chunk.doc_id
    return f"{label}, p. {chunk.page}" if chunk.page is not None else label


def split_sentences(text: str, lang: str = "en") -> list[str]:
    """Sentence split with NLTK Punkt when its data is installed, a regex otherwise."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    punkt_lang = _PUNKT_LANG.get(lang)
    if punkt_lang:
        try:
            from nltk.tokenize import sent_tokenize

            return [s.strip() for s in sent_tokenize(text, language=punkt_lang) if s.strip()]
        except LookupError:
            pass
    return regex_split_sentences(text)


def regex_split_sentences(text: str) -> list[str]:
    """Dependency-free splitter that does not break after common abbreviations or initials."""
    pieces = _BOUNDARY.split(re.sub(r"\s+", " ", text).strip())
    sentences: list[str] = []
    for piece in pieces:
        if sentences:
            last = sentences[-1].rstrip(".").rsplit(" ", 1)[-1].lower()
            if last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha()):
                sentences[-1] = f"{sentences[-1]} {piece}"
                continue
        sentences.append(piece)
    return [s.strip() for s in sentences if s.strip()]


@lru_cache(maxsize=8)
def _stopwords(lang: str) -> frozenset[str]:
    name = _NLTK_STOP_LANG.get(lang)
    if name:
        try:
            from nltk.corpus import stopwords

            return frozenset(stopwords.words(name))
        except (LookupError, OSError):
            pass
    return _FALLBACK_STOPWORDS if lang == "en" else frozenset()


@lru_cache(maxsize=8)
def _stemmer(lang: str):
    name = _SNOWBALL_LANG.get(lang)
    if not name:
        return None
    import snowballstemmer

    return snowballstemmer.stemmer(name)


def terms(text: str, lang: str = "en") -> list[str]:
    """Lowercased, stopword-free, stemmed word tokens."""
    stops, stemmer = _stopwords(lang), _stemmer(lang)
    words = [w for w in _WORD.findall(text.lower()) if w not in stops and not (w.isdigit() and len(w) > 4)]
    return stemmer.stemWords(words) if stemmer else words


def bm25_relevance(sent_terms: list[list[str]], query_terms: list[str], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """BM25 score of every sentence for the query, treating sentences as documents."""
    n = len(sent_terms)
    if n == 0 or not query_terms:
        return np.zeros(n)
    df = Counter(t for ts in sent_terms for t in set(ts))
    lengths = np.array([max(len(ts), 1) for ts in sent_terms], dtype=float)
    avg = lengths.mean()
    scores = np.zeros(n)
    for q in set(query_terms):
        if q not in df:
            continue
        idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
        tf = np.array([ts.count(q) for ts in sent_terms], dtype=float)
        scores += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths / avg))
    return scores


def tfidf_matrix(sent_terms: list[list[str]]) -> np.ndarray:
    """L2-normalised TF-IDF rows built from the sentences themselves (no min_df)."""
    vocab = {t: i for i, t in enumerate(sorted({t for ts in sent_terms for t in ts}))}
    n = len(sent_terms)
    m = np.zeros((n, max(len(vocab), 1)))
    for row, ts in enumerate(sent_terms):
        for t, c in Counter(ts).items():
            m[row, vocab[t]] = 1 + math.log(c)
    idf = np.log((1 + n) / (1 + (m > 0).sum(axis=0))) + 1
    m *= idf
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


def _normalise(x: np.ndarray) -> np.ndarray:
    top = x.max() if len(x) else 0.0
    return x / top if top > 0 else np.zeros_like(x)


def score_sentences(
    sentences: list[str],
    query: str,
    lang: str = "en",
    *,
    salience_weight: float = 0.3,
    position_weight: float = 0.1,
    embed: Embed | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (scores, tfidf rows): query relevance + document salience, times a position prior."""
    sent_terms = [terms(s, lang) for s in sentences]
    vecs = tfidf_matrix(sent_terms)
    relevance = _normalise(bm25_relevance(sent_terms, terms(query, lang)))
    if embed is not None and query.strip():
        e = embed([query] + sentences)
        relevance = 0.5 * relevance + 0.5 * _normalise(np.clip(e[1:] @ e[0], 0, None))
    centroid = vecs.sum(axis=0)
    salience = _normalise(vecs @ centroid) if centroid.any() else np.zeros(len(sentences))
    prior = 1 + position_weight / (1 + np.arange(len(sentences)))
    return (relevance + salience_weight * salience) * prior, vecs


def mmr_select(
    scores: np.ndarray,
    vecs: np.ndarray,
    lengths: list[int],
    *,
    max_words: int | None = None,
    max_items: int | None = None,
    lambda_: float = 0.7,
) -> list[int]:
    """Maximal Marginal Relevance under a word budget; returns indices in selection order."""
    rel = _normalise(scores)
    chosen: list[int] = []
    left = set(range(len(scores)))
    used = 0
    while left and (max_items is None or len(chosen) < max_items):
        fits = [i for i in left if max_words is None or used + lengths[i] <= max_words]
        if not fits:
            break
        redundancy = (vecs[fits] @ vecs[chosen].T).max(axis=1) if chosen else np.zeros(len(fits))
        value = lambda_ * rel[fits] - (1 - lambda_) * redundancy
        best = fits[int(np.lexsort((np.array(fits), -value))[0])]
        chosen.append(best)
        used += lengths[best]
        left.discard(best)
    return chosen


def query_focused_summary(
    text: str, query: str, ratio: float = 0.2, lang: str = "en", *, embed: Embed | None = None
) -> list[str]:
    """Improved ``custom_summ``: BM25 relevance, salience, position prior and MMR; sentences in text order."""
    sentences = split_sentences(text, lang)
    if not sentences:
        return []
    k = max(1, math.ceil(len(sentences) * ratio)) if ratio < 1 else int(ratio)
    scores, vecs = score_sentences(sentences, query, lang, embed=embed)
    picked = mmr_select(scores, vecs, [len(s.split()) for s in sentences], max_items=k)
    return [sentences[i] for i in sorted(picked)]


def greedy_coverage_summary(text: str, max_words: int = 120, lang: str = "en", query: str = "") -> list[str]:
    """GreedSum-style selection: take the sentence with the most uncovered TF-IDF weight, then drop its terms."""
    sentences = split_sentences(text, lang)
    sent_terms = [terms(s, lang) for s in sentences]
    weights = tfidf_matrix(sent_terms)
    boost = 1 + _normalise(bm25_relevance(sent_terms, terms(query, lang)))
    covered = np.zeros(weights.shape[1], dtype=bool)
    chosen: list[int] = []
    used = 0
    while True:
        gain = (weights * ~covered).sum(axis=1) * boost
        gain[chosen] = -1
        order = [i for i in np.argsort(-gain, kind="stable") if gain[i] > 0]
        nxt = next((i for i in order if used + len(sentences[i].split()) <= max_words), None)
        if nxt is None:
            break
        chosen.append(int(nxt))
        used += len(sentences[nxt].split())
        covered |= weights[nxt] > 0
    return [sentences[i] for i in sorted(chosen)]


def _dedup_key(sentence: str) -> str:
    return " ".join(_WORD.findall(sentence.lower()))


def hierarchical_compress(
    passages: list[Passage],
    query: str,
    ratio: float = 0.2,
    max_words: int = 400,
    lang: str = "en",
    *,
    embed: Embed | None = None,
    lambda_: float = 0.7,
    rank_weight: float = 0.2,
) -> CompressedContext:
    """Two-level compression: top sentences per passage, then MMR over the pool under ``max_words``."""
    pool = _candidates(passages, query, ratio, lang, embed)
    meta = {"input_words": sum(len(p.chunk.text.split()) for p in passages), "candidates": len(pool)}
    if not pool or max_words <= 1:
        return CompressedContext(meta=meta)
    texts = [c["text"] for c in pool]
    scores, vecs = score_sentences(texts, query, lang, embed=embed, position_weight=0.0)
    scores = scores * np.array([1 + rank_weight / c["rank"] for c in pool])
    picked = mmr_select(scores, vecs, [len(t.split()) for t in texts], max_words=max_words, lambda_=lambda_)
    if not picked:
        best = int(np.argmax(scores))
        pool[best]["text"] = " ".join(texts[best].split()[: max_words - 1] + ["..."])
        picked = [best]
    picked.sort(key=lambda i: (pool[i]["rank"], pool[i]["pos"]))
    return CompressedContext([(pool[i]["text"], pool[i]["chunk_id"]) for i in picked], meta)


ABSTRACTIVE_COMPRESS_PROMPT = """You compress study material for a tutor.
Question: {query}

Passages (each starts with its id in square brackets):
{passages}

Write at most {max_words} words of notes that contain only facts from the passages needed to answer the question.
Put each fact on its own line and end the line with the id of the passage it comes from, like this:
Constantine founded Constantinople in AD 330. [gibbon-2-p88]
If the passages do not help with the question, reply with the single word NONE."""

_TAGGED_LINE = re.compile(r"^\s*(?:[-*]\s*)?(.+?)\s*\[([^\[\]]+)\]\s*$")


def abstractive_compress(passages: list[Passage], query: str, llm: LLMClient, max_words: int = 150) -> CompressedContext:
    """Let an LLM rewrite the passages into short notes; lines without a known chunk id are dropped."""
    known = {p.chunk.id for p in passages}
    block = "\n".join(f"[{p.chunk.id}] {p.chunk.text}" for p in passages)
    prompt = ABSTRACTIVE_COMPRESS_PROMPT.format(query=query, passages=block, max_words=max_words)
    reply = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=2 * max_words + 50)
    sentences, dropped, used = [], 0, 0
    for line in reply.text.splitlines():
        m = _TAGGED_LINE.match(line)
        if m and m.group(2).strip() in known and used + len(m.group(1).split()) <= max_words:
            sentences.append((m.group(1).strip(), m.group(2).strip()))
            used += len(m.group(1).split())
        elif line.strip() and line.strip().upper() != "NONE":
            dropped += 1
    meta = {"input_words": sum(len(p.chunk.text.split()) for p in passages), "dropped_lines": dropped, "usage": reply.usage}
    return CompressedContext(sentences, meta)


def compression_stats(
    context_text: str, passages: list[Passage], reference: str | None = None, must_contain: tuple[str, ...] = ()
) -> dict[str, float]:
    """Words in and out, saving, ROUGE-1 recall against a reference answer, and how many key facts survived."""
    words_in = sum(len(p.chunk.text.split()) for p in passages)
    words_out = len(context_text.split())
    stats = {"words_in": words_in, "words_out": words_out, "saving": 1 - words_out / words_in if words_in else 0.0}
    if reference is not None:
        ref, out = Counter(_WORD.findall(reference.lower())), Counter(_WORD.findall(context_text.lower()))
        stats["rouge1_recall"] = sum((ref & out).values()) / max(sum(ref.values()), 1)
    if must_contain:
        stats["support"] = sum(f.lower() in context_text.lower() for f in must_contain) / len(must_contain)
    return stats


def _candidates(passages: list[Passage], query: str, ratio: float, lang: str, embed: Embed | None) -> list[dict]:
    """First level: the best sentences of each on-topic passage, minus duplicates from chunk overlap."""
    q = set(terms(query, lang))
    ranked = [(p.rank or r, p) for r, p in enumerate(passages, 1)]
    on_topic = [(r, p) for r, p in ranked if q & set(terms(p.chunk.text, lang))]
    pool: list[dict] = []
    seen: set[str] = set()
    for rank, p in on_topic if on_topic and embed is None else ranked:
        for sentence in query_focused_summary(p.chunk.text, query, ratio, lang, embed=embed):
            key = _dedup_key(sentence)
            if key and key not in seen:
                seen.add(key)
                pool.append({"text": sentence, "chunk_id": p.chunk.id, "rank": rank, "pos": len(pool)})
    return pool
