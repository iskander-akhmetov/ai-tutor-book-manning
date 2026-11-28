"""Short-term conversation memory, a long-term learner profile and SM-2 review scheduling.

The tutor of the course was stateless: every question started from zero. This
module gives it two kinds of memory. ``ConversationMemory`` keeps the last turns
of one session and folds older turns into a short LLM-written summary.
``LearnerStore`` keeps a small profile per learner in sqlite3: level, language,
topics asked about, quiz results, mastery estimates and spaced-repetition cards.
"""
from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..llm import LLMClient, Message

MASTERY_ALPHA = 0.3
MASTERY_PRIOR = 0.0
MAX_QUESTION_CHARS = 300


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _iso(dt: datetime) -> str:
    return _utc(dt).isoformat(timespec="seconds")


@dataclass
class Card:
    """One reviewable item (a quiz question or a topic) for one learner."""

    learner_id: str
    item_id: str
    easiness: float = 2.5
    interval_days: int = 0
    repetitions: int = 0
    due: datetime = field(default_factory=_utcnow)


def sm2_update(card: Card, quality: int, now: datetime | None = None) -> Card:
    """Return the card after one review graded ``quality`` (0..5), following SM-2."""
    if not 0 <= quality <= 5:
        raise ValueError(f"quality must be in 0..5, got {quality}")
    now = _utc(now or _utcnow())
    if quality < 3:
        return replace(card, repetitions=0, interval_days=1, due=now + timedelta(days=1))
    q = 5 - quality
    easiness = max(1.3, card.easiness + 0.1 - q * (0.08 + q * 0.02))
    repetitions = card.repetitions + 1
    if repetitions == 1:
        interval = 1
    elif repetitions == 2:
        interval = 6
    else:
        interval = math.ceil(round(card.interval_days * easiness, 6))
    return replace(card, easiness=round(easiness, 4), interval_days=interval,
                   repetitions=repetitions, due=now + timedelta(days=interval))


def quality_from_score(score: float) -> int:
    """Map a quiz score in 0..1 to the SM-2 quality scale 0..5."""
    return int(round(min(1.0, max(0.0, score)) * 5))


def ewma_mastery(scores: list[float], alpha: float = MASTERY_ALPHA, prior: float = MASTERY_PRIOR) -> float:
    """Exponentially weighted mean of scores in time order, starting from ``prior``."""
    m = prior
    for s in scores:
        m = alpha * s + (1 - alpha) * m
    return m


SCHEMA = """
CREATE TABLE IF NOT EXISTS learners (
    learner_id TEXT PRIMARY KEY,
    level      TEXT NOT NULL DEFAULT 'intermediate',
    lang       TEXT NOT NULL DEFAULT 'en',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS interactions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id TEXT NOT NULL REFERENCES learners(learner_id) ON DELETE CASCADE,
    topic      TEXT NOT NULL,
    question   TEXT,
    source     TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quiz_results (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    learner_id TEXT NOT NULL REFERENCES learners(learner_id) ON DELETE CASCADE,
    item_id    TEXT NOT NULL,
    topic      TEXT NOT NULL,
    score      REAL NOT NULL CHECK (score BETWEEN 0 AND 1),
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS cards (
    learner_id    TEXT NOT NULL REFERENCES learners(learner_id) ON DELETE CASCADE,
    item_id       TEXT NOT NULL,
    easiness      REAL NOT NULL,
    interval_days INTEGER NOT NULL,
    repetitions   INTEGER NOT NULL,
    due           TEXT NOT NULL,
    PRIMARY KEY (learner_id, item_id)
);
CREATE INDEX IF NOT EXISTS idx_cards_due ON cards(learner_id, due);
"""

LEARNER_TABLES = ("cards", "quiz_results", "interactions", "learners")


class LearnerStore:
    """Long-term learner memory in one sqlite3 file (or in memory for tests)."""

    def __init__(self, path: str | Path = ":memory:", *, keep_question_text: bool = True,
                 retention_days: int | None = None):
        self.keep_question_text = keep_question_text
        self.retention_days = retention_days
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA secure_delete = ON")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        self.conn.close()

    def upsert_learner(self, learner_id: str, level: str = "intermediate", lang: str = "en") -> None:
        now = _iso(_utcnow())
        with self.conn:
            self.conn.execute(
                "INSERT INTO learners (learner_id, level, lang, created_at, updated_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(learner_id) DO UPDATE SET level = excluded.level, lang = excluded.lang, "
                "updated_at = excluded.updated_at",
                (learner_id, level, lang, now, now),
            )

    def _ensure(self, learner_id: str) -> None:
        now = _iso(_utcnow())
        self.conn.execute(
            "INSERT OR IGNORE INTO learners (learner_id, created_at, updated_at) VALUES (?, ?, ?)",
            (learner_id, now, now),
        )

    def get_profile(self, learner_id: str) -> dict:
        """Everything the tutor may use about a learner; empty dict if unknown."""
        row = self.conn.execute("SELECT * FROM learners WHERE learner_id = ?", (learner_id,)).fetchone()
        if row is None:
            return {}
        topics = [r[0] for r in self.conn.execute(
            "SELECT topic FROM interactions WHERE learner_id = ? GROUP BY topic ORDER BY MIN(id)", (learner_id,))]
        n_quiz, mean_score = self.conn.execute(
            "SELECT COUNT(*), AVG(score) FROM quiz_results WHERE learner_id = ?", (learner_id,)).fetchone()
        return {
            "learner_id": learner_id,
            "level": row["level"],
            "lang": row["lang"],
            "topics_covered": topics,
            "quizzes_taken": n_quiz,
            "mean_quiz_score": round(mean_score, 3) if mean_score is not None else None,
            "mastery": {t: round(m, 3) for t, m in self.mastery(learner_id).items()},
            "reviews_due": len(self.due_reviews(learner_id)),
        }

    def record_interaction(self, learner_id: str, topic: str, question: str, source: str) -> None:
        text = question[:MAX_QUESTION_CHARS] if self.keep_question_text else None
        with self.conn:
            self._ensure(learner_id)
            self.conn.execute(
                "INSERT INTO interactions (learner_id, topic, question, source, created_at) VALUES (?, ?, ?, ?, ?)",
                (learner_id, topic, text, source, _iso(_utcnow())),
            )

    def record_quiz(self, learner_id: str, item_id: str, topic: str, score: float,
                    *, now: datetime | None = None) -> Card:
        """Store a graded quiz answer (score 0..1) and reschedule the item with SM-2."""
        now = now or _utcnow()
        with self.conn:
            self._ensure(learner_id)
            self.conn.execute(
                "INSERT INTO quiz_results (learner_id, item_id, topic, score, created_at) VALUES (?, ?, ?, ?, ?)",
                (learner_id, item_id, topic, float(score), _iso(now)),
            )
        card = self.get_card(learner_id, item_id) or Card(learner_id, item_id, due=now)
        card = sm2_update(card, quality_from_score(score), now=now)
        self.save_card(card)
        return card

    def mastery(self, learner_id: str) -> dict[str, float]:
        """Topic -> exponentially weighted quiz score in 0..1."""
        by_topic: dict[str, list[float]] = {}
        for r in self.conn.execute(
                "SELECT topic, score FROM quiz_results WHERE learner_id = ? ORDER BY created_at, id", (learner_id,)):
            by_topic.setdefault(r["topic"], []).append(r["score"])
        return {t: ewma_mastery(s) for t, s in by_topic.items()}

    def get_card(self, learner_id: str, item_id: str) -> Card | None:
        r = self.conn.execute("SELECT * FROM cards WHERE learner_id = ? AND item_id = ?",
                              (learner_id, item_id)).fetchone()
        return self._card(r) if r else None

    @staticmethod
    def _card(r: sqlite3.Row) -> Card:
        return Card(r["learner_id"], r["item_id"], r["easiness"], r["interval_days"], r["repetitions"],
                    datetime.fromisoformat(r["due"]))

    def save_card(self, card: Card) -> None:
        with self.conn:
            self._ensure(card.learner_id)
            self.conn.execute(
                "INSERT INTO cards VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(learner_id, item_id) DO UPDATE SET "
                "easiness = excluded.easiness, interval_days = excluded.interval_days, "
                "repetitions = excluded.repetitions, due = excluded.due",
                (card.learner_id, card.item_id, card.easiness, card.interval_days, card.repetitions, _iso(card.due)),
            )

    def due_reviews(self, learner_id: str, now: datetime | None = None) -> list[Card]:
        rows = self.conn.execute("SELECT * FROM cards WHERE learner_id = ? AND due <= ? ORDER BY due",
                                 (learner_id, _iso(now or _utcnow())))
        return [self._card(r) for r in rows]

    def forget_learner(self, learner_id: str) -> None:
        """Delete every row about a learner (right to erasure)."""
        with self.conn:
            for table in LEARNER_TABLES:
                self.conn.execute(f"DELETE FROM {table} WHERE learner_id = ?", (learner_id,))

    def purge_expired(self, now: datetime | None = None) -> int:
        """Delete interactions older than ``retention_days``; returns the number of rows removed."""
        if self.retention_days is None:
            return 0
        cutoff = _iso(_utc(now or _utcnow()) - timedelta(days=self.retention_days))
        with self.conn:
            cur = self.conn.execute("DELETE FROM interactions WHERE created_at < ?", (cutoff,))
        return cur.rowcount


SUMMARY_PROMPT = """You maintain the memory of a history tutor.
Update the running summary of the conversation with the new turns below.
Keep: the topics discussed, what the learner understood or got wrong, open questions, and the learner's stated preferences (language, level).
Drop: greetings, small talk, and any personal details such as names, contacts, school or age.
Write at most 80 words in plain sentences, in English.

Current summary:
{previous}

New turns:
{transcript}

Updated summary:"""


class ConversationMemory:
    """Window of recent turns plus an LLM summary of everything older."""

    def __init__(self, max_turns: int = 8, llm: LLMClient | None = None):
        if max_turns < 2:
            raise ValueError("max_turns must be at least 2")
        self.max_turns = max_turns
        self.llm = llm
        self.turns: list[Message] = []
        self.summary = ""

    def add(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})
        if len(self.turns) > self.max_turns:
            keep = self.max_turns // 2
            old, self.turns = self.turns[:-keep], self.turns[-keep:]
            if self.llm is not None:
                self.summary = self._summarize(old)

    def _summarize(self, old: list[Message]) -> str:
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in old)
        prompt = SUMMARY_PROMPT.format(previous=self.summary or "(empty)", transcript=transcript)
        return self.llm.chat([{"role": "user", "content": prompt}], max_tokens=200).text.strip()

    def messages(self) -> list[Message]:
        head: list[Message] = []
        if self.summary:
            head.append({"role": "system", "content": f"Summary of the earlier conversation: {self.summary}"})
        return head + list(self.turns)

    def clear(self) -> None:
        self.turns, self.summary = [], ""
