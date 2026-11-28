"""Answer caches that do not serve stale or wrong answers.

``ExactCache`` keys answers by the normalized question, the answer source, the
learner level and the corpus version, with an optional time-to-live and JSON or
sqlite persistence (never pickle). ``SemanticCache`` reuses an answer for a
paraphrased question when the embeddings are close enough and a lexical guard
agrees that both questions ask about the same thing.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
import unicodedata
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .types import Answer, Chunk, Citation, Passage

DEFAULT_TTL_BY_SOURCE: dict[str, float | None] = {"corpus": None, "model": 7 * 86400.0, "web": 86400.0}
WH_WORDS = frozenset({"when", "who", "whom", "whose", "where", "why", "how", "what", "which"})


def normalize_query(query: str) -> str:
    """Unicode-normalize, lowercase, collapse spaces and drop trailing punctuation."""
    q = unicodedata.normalize("NFKC", query).casefold()
    q = re.sub(r"\s+", " ", q).strip()
    return q.rstrip("?!. ")


def answer_to_dict(a: Answer) -> dict:
    """Plain JSON-serialisable dict for an ``Answer`` (passages included)."""
    return asdict(a)


def answer_from_dict(d: dict) -> Answer:
    """Inverse of :func:`answer_to_dict`."""
    d = dict(d)
    d["citations"] = [Citation(**c) for c in d.get("citations", [])]
    d["passages"] = [
        Passage(chunk=Chunk.from_dict(p["chunk"]), score=p["score"], rank=p.get("rank", 0), retriever=p.get("retriever", ""))
        for p in d.get("passages", [])
    ]
    return Answer(**d)


def is_cacheable(answer: Answer) -> bool:
    """Never cache technical failures; everything else is a policy decision of the key."""
    return not answer.meta.get("error") and bool(answer.text.strip())


class ExactCache:
    """Exact-match answer cache with TTL and optional JSON or sqlite persistence.

    ``path=None`` keeps entries in memory, ``*.json`` writes a JSON file after
    every ``set``, any other suffix (``.sqlite``, ``.db``) uses sqlite3.
    """

    def __init__(self, path: str | Path | None = None, ttl_s: float | None = None):
        self.path = Path(path) if path is not None else None
        self.ttl_s = ttl_s
        self.hits = 0
        self.misses = 0
        self._mem: dict[str, tuple[float, dict]] = {}
        self._db: sqlite3.Connection | None = None
        if self.path is None:
            return
        if self.path.suffix.lower() == ".json":
            if self.path.exists():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                self._mem = {k: (v["stored_at"], v["answer"]) for k, v in raw.items()}
        else:
            self._db = sqlite3.connect(str(self.path))
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, stored_at REAL, payload TEXT)"
            )
            self._db.commit()

    def key(self, query: str, source: str, level: str, corpus_version: str, *, mode: str = "explain") -> str:
        parts = [normalize_query(query), source, level, corpus_version]
        if mode != "explain":
            parts.append(mode)
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _read(self, key: str) -> tuple[float, dict] | None:
        if self._db is None:
            return self._mem.get(key)
        row = self._db.execute("SELECT stored_at, payload FROM answers WHERE key = ?", (key,)).fetchone()
        return (row[0], json.loads(row[1])) if row else None

    def _expired(self, stored_at: float) -> bool:
        return self.ttl_s is not None and time.time() - stored_at > self.ttl_s

    def get(self, key: str) -> Answer | None:
        entry = self._read(key)
        if entry is None or self._expired(entry[0]):
            if entry is not None:
                self.delete(key)
            self.misses += 1
            return None
        self.hits += 1
        answer = answer_from_dict(entry[1])
        answer.meta["cache"] = "exact"
        return answer

    def set(self, key: str, answer: Answer) -> None:
        if not is_cacheable(answer):
            return
        stored_at, payload = time.time(), answer_to_dict(answer)
        if self._db is not None:
            self._db.execute(
                "INSERT OR REPLACE INTO answers VALUES (?, ?, ?)",
                (key, stored_at, json.dumps(payload, ensure_ascii=False)),
            )
            self._db.commit()
            return
        self._mem[key] = (stored_at, payload)
        self._flush()

    def delete(self, key: str) -> None:
        if self._db is not None:
            self._db.execute("DELETE FROM answers WHERE key = ?", (key,))
            self._db.commit()
        elif self._mem.pop(key, None) is not None:
            self._flush()

    def purge_expired(self) -> int:
        """Remove expired entries; returns how many were removed."""
        if self.ttl_s is None:
            return 0
        cutoff = time.time() - self.ttl_s
        if self._db is not None:
            n = self._db.execute("DELETE FROM answers WHERE stored_at < ?", (cutoff,)).rowcount
            self._db.commit()
            return n
        old = [k for k, (t, _) in self._mem.items() if t < cutoff]
        for k in old:
            del self._mem[k]
        self._flush()
        return len(old)

    def _flush(self) -> None:
        if self.path is not None and self._db is None:
            data = {k: {"stored_at": t, "answer": a} for k, (t, a) in self._mem.items()}
            self.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def __len__(self) -> int:
        if self._db is not None:
            return self._db.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
        return len(self._mem)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None


def key_terms(query: str) -> tuple[str | None, frozenset[str]]:
    """Question word plus names and numbers: the parts a paraphrase must keep."""
    tokens = re.findall(r"[^\W_]+", query)
    wh = next((t.lower() for t in tokens if t.lower() in WH_WORDS), None)
    terms = {t.lower() for i, t in enumerate(tokens) if t.isdigit() or (i > 0 and t[:1].isupper())}
    return wh, frozenset(terms)


def source_caches(folder: str | Path | None = None) -> dict[str, ExactCache]:
    """One exact cache per answer source, each with its own TTL from ``DEFAULT_TTL_BY_SOURCE``."""
    caches = {}
    for source, ttl in DEFAULT_TTL_BY_SOURCE.items():
        path = Path(folder) / f"cache_{source}.sqlite" if folder is not None else None
        caches[source] = ExactCache(path, ttl_s=ttl)
    return caches


class SemanticCache:
    """Embedding-similarity cache, partitioned by source, corpus version and level.

    ``embedder`` is anything with ``encode_queries(list[str]) -> np.ndarray``
    returning L2-normalised rows. A hit needs cosine >= ``threshold`` and,
    when ``guard`` is on, the same question word, names and numbers.
    """

    def __init__(self, embedder: Any, threshold: float = 0.92, max_items: int = 10_000, *, guard: bool = True):
        self.embedder = embedder
        self.threshold = threshold
        self.max_items = max_items
        self.guard = guard
        self._buckets: dict[tuple[str, str, str | None], dict[str, list]] = {}
        self._order: list[tuple[tuple[str, str, str | None], str]] = []
        self.hits = 0
        self.misses = 0
        self.guard_rejections = 0

    def _embed(self, query: str) -> np.ndarray:
        v = np.asarray(self.embedder.encode_queries([query]), dtype=np.float32)[0]
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def get(self, query: str, source: str, corpus_version: str, *, level: str | None = None) -> tuple[Answer, float] | None:
        bucket = self._buckets.get((source, corpus_version, level))
        if not bucket or not bucket["queries"]:
            self.misses += 1
            return None
        sims = np.vstack(bucket["vectors"]) @ self._embed(query)
        best = int(np.argmax(sims))
        score = float(sims[best])
        if score < self.threshold:
            self.misses += 1
            return None
        if self.guard and key_terms(query) != key_terms(bucket["queries"][best]):
            self.guard_rejections += 1
            self.misses += 1
            return None
        self.hits += 1
        answer = answer_from_dict(bucket["answers"][best])
        answer.meta.update(cache="semantic", cache_similarity=score, cached_question=bucket["queries"][best])
        return answer, score

    def set(self, query: str, source: str, corpus_version: str, answer: Answer, *, level: str | None = None) -> None:
        if not is_cacheable(answer) or answer.abstained:
            return
        bk = (source, corpus_version, level)
        bucket = self._buckets.setdefault(bk, {"queries": [], "vectors": [], "answers": []})
        if query in bucket["queries"]:
            i = bucket["queries"].index(query)
            bucket["answers"][i] = answer_to_dict(answer)
            return
        bucket["queries"].append(query)
        bucket["vectors"].append(self._embed(query))
        bucket["answers"].append(answer_to_dict(answer))
        self._order.append((bk, query))
        while len(self._order) > self.max_items:
            self._evict_oldest()

    def _evict_oldest(self) -> None:
        bk, query = self._order.pop(0)
        bucket = self._buckets[bk]
        i = bucket["queries"].index(query)
        for field in ("queries", "vectors", "answers"):
            bucket[field].pop(i)

    def __len__(self) -> int:
        return len(self._order)
