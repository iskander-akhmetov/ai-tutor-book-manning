"""Structured JSONL events: one line per answer, per feedback and per implicit signal."""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from ..types import Answer, Chunk

SCHEMA_VERSION = 1
MAX_TEXT_CHARS = 2000
SIGNALS = ("rephrase", "abandon", "press_model_fallback", "press_web_fallback", "copy_citation", "open_source")


def _default_redact(text: str) -> str:
    from ..serve.safety import redact_pii
    return redact_pii(text)


def pseudonymize(value: str | None) -> str | None:
    """Stable, non-reversible handle for a session id (never store the raw id)."""
    if not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def corpus_fingerprint(chunks: Iterable[Chunk]) -> str:
    """Short content hash of a chunk set; changes whenever any chunk id or text changes."""
    h = hashlib.sha256()
    for c in sorted(chunks, key=lambda c: c.id):
        h.update(c.id.encode("utf-8"))
        h.update(b"\x00")
        h.update(c.text.encode("utf-8"))
    return h.hexdigest()[:12]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class EventLogger:
    """Append-only JSONL logger. Every free-text field passes through ``redact`` first."""

    def __init__(
        self,
        path: str | Path,
        *,
        redact: Callable[[str], str] | None = None,
        corpus_version: str = "unknown",
        clock: Callable[[], datetime] = _now,
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._redact = redact
        self.corpus_version = corpus_version
        self._clock = clock
        self._lock = threading.Lock()

    def _clean(self, text: str | None) -> str | None:
        if text is None:
            return None
        if self._redact is None:
            self._redact = _default_redact
        return self._redact(text)[:MAX_TEXT_CHARS]

    def _write(self, event: dict[str, Any]) -> None:
        event = {"v": SCHEMA_VERSION, "ts": self._clock().isoformat(timespec="seconds"), **event}
        line = json.dumps(event, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def log_answer(
        self, *, answer_id: str, question: str, answer: Answer, session_id: str | None, latency_ms: float
    ) -> None:
        meta = answer.meta or {}
        self._write({
            "type": "answer",
            "answer_id": answer_id,
            "session": pseudonymize(session_id),
            "question": self._clean(question),
            "answer": self._clean(answer.text),
            "source": answer.source,
            "abstained": bool(answer.abstained),
            "citations": [c.chunk_id or c.url for c in answer.citations],
            "latency_ms": round(float(latency_ms), 1),
            "model": meta.get("model"),
            "corpus_version": meta.get("corpus_version", self.corpus_version),
            "level": meta.get("level"),
            "mode": meta.get("mode"),
            "cache_hit": bool(meta.get("cache_hit", False) or meta.get("cache")),
            "prompt_tokens": answer.usage.get("prompt_tokens"),
            "completion_tokens": answer.usage.get("completion_tokens"),
        })

    def log_feedback(self, *, answer_id: str, rating: int, comment: str | None) -> None:
        self._write({
            "type": "feedback",
            "answer_id": answer_id,
            "rating": int(rating),
            "comment": self._clean(comment),
        })

    def log_signal(self, *, kind: str, answer_id: str | None = None, session_id: str | None = None) -> None:
        """Implicit feedback the client observes, e.g. ``press_web_fallback`` after an abstention."""
        if kind not in SIGNALS:
            raise ValueError(f"unknown signal {kind!r}; expected one of {SIGNALS}")
        self._write({"type": "signal", "kind": kind, "answer_id": answer_id, "session": pseudonymize(session_id)})


def read_events(path: str | Path) -> list[dict]:
    """All events in file order; malformed lines (e.g. a torn last write) are skipped."""
    p = Path(path)
    if not p.exists():
        return []
    events = []
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return events
