"""FSRS-5 review scheduling: a stability/difficulty memory model as an alternative to SM-2.

Formulas and the 19 default weights follow FSRS-5 as published on the
open-spaced-repetition wiki ("The Algorithm") and implemented in py-fsrs 5.1.3.
Minute-level learning steps and interval fuzzing are left out: the tutor
schedules whole days, and a pure function is easier to test and replay.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import IntEnum

from .memory import _utc, _utcnow, quality_from_score

DEFAULT_WEIGHTS = (
    0.40255, 1.18385, 3.173, 15.69105, 7.1949, 0.5345, 1.4604, 0.0046, 1.54575, 0.1192,
    1.01925, 1.9395, 0.11, 0.29605, 2.2698, 0.2315, 2.9898, 0.51655, 0.6621,
)
DECAY = -0.5
FACTOR = 0.9 ** (1 / DECAY) - 1
DESIRED_RETENTION = 0.9
MAX_INTERVAL_DAYS = 36500


class Rating(IntEnum):
    AGAIN = 1
    HARD = 2
    GOOD = 3
    EASY = 4


@dataclass
class FSRSCard:
    """FSRS memory state of one item for one learner; stability is None before the first review."""

    learner_id: str
    item_id: str
    stability: float | None = None
    difficulty: float | None = None
    interval_days: int = 0
    repetitions: int = 0
    lapses: int = 0
    last_review: datetime | None = None
    due: datetime = field(default_factory=_utcnow)


def retrievability(elapsed_days: float, stability: float) -> float:
    """Probability of recall after ``elapsed_days``; equals 0.9 when elapsed_days == stability."""
    return (1 + FACTOR * elapsed_days / stability) ** DECAY


def next_interval(stability: float, desired_retention: float = DESIRED_RETENTION) -> int:
    """Whole days until retrievability falls to ``desired_retention``."""
    days = stability / FACTOR * (desired_retention ** (1 / DECAY) - 1)
    return min(max(round(days), 1), MAX_INTERVAL_DAYS)


def _clamp(d: float) -> float:
    return min(max(d, 1.0), 10.0)


def initial_stability(rating: Rating, w: tuple[float, ...] = DEFAULT_WEIGHTS) -> float:
    return max(w[rating - 1], 0.1)


def initial_difficulty(rating: Rating, w: tuple[float, ...] = DEFAULT_WEIGHTS) -> float:
    return _clamp(w[4] - math.exp(w[5] * (rating - 1)) + 1)


def next_difficulty(d: float, rating: Rating, w: tuple[float, ...] = DEFAULT_WEIGHTS) -> float:
    """Linear damping towards 10, then mean reversion towards the initial difficulty of Easy."""
    damped = d - w[6] * (rating - 3) * (10 - d) / 9
    return _clamp(w[7] * initial_difficulty(Rating.EASY, w) + (1 - w[7]) * damped)


def next_stability(d: float, s: float, r: float, rating: Rating,
                   w: tuple[float, ...] = DEFAULT_WEIGHTS) -> float:
    """Stability after a review on a later day, given retrievability ``r`` at review time."""
    if rating == Rating.AGAIN:
        lapse = w[11] * d ** -w[12] * ((s + 1) ** w[13] - 1) * math.exp((1 - r) * w[14])
        return min(lapse, s / math.exp(w[17] * w[18]))
    hard = w[15] if rating == Rating.HARD else 1.0
    easy = w[16] if rating == Rating.EASY else 1.0
    growth = math.exp(w[8]) * (11 - d) * s ** -w[9] * (math.exp((1 - r) * w[10]) - 1)
    return s * (1 + growth * hard * easy)


def short_term_stability(s: float, rating: Rating, w: tuple[float, ...] = DEFAULT_WEIGHTS) -> float:
    """Stability after a second review on the same day."""
    return s * math.exp(w[17] * (rating - 3 + w[18]))


def fsrs_update(card: FSRSCard, rating: Rating, now: datetime | None = None, *,
                desired_retention: float = DESIRED_RETENTION,
                w: tuple[float, ...] = DEFAULT_WEIGHTS) -> FSRSCard:
    """Return the card after one review, due when predicted recall drops to ``desired_retention``."""
    rating = Rating(rating)
    now = _utc(now or _utcnow())
    if card.stability is None or card.difficulty is None or card.last_review is None:
        s, d = initial_stability(rating, w), initial_difficulty(rating, w)
    else:
        elapsed = max(0, (now - _utc(card.last_review)).days)
        if elapsed < 1:
            s = short_term_stability(card.stability, rating, w)
        else:
            s = next_stability(card.difficulty, card.stability,
                               retrievability(elapsed, card.stability), rating, w)
        d = next_difficulty(card.difficulty, rating, w)
    interval = next_interval(s, desired_retention)
    failed = rating == Rating.AGAIN
    return replace(card, stability=s, difficulty=d, interval_days=interval,
                   repetitions=0 if failed else card.repetitions + 1,
                   lapses=card.lapses + int(failed),
                   last_review=now, due=now + timedelta(days=interval))


def rating_from_quality(quality: int) -> Rating:
    """Map SM-2 quality 0..5 to a rating; below 3 is a lapse, as in SM-2."""
    if not 0 <= quality <= 5:
        raise ValueError(f"quality must be in 0..5, got {quality}")
    return Rating.AGAIN if quality < 3 else Rating(quality - 1)


def rating_from_score(score: float | bool) -> Rating:
    """Map a grader score in 0..1 to a rating; a bare correct/incorrect becomes Good/Again."""
    if isinstance(score, bool):
        return Rating.GOOD if score else Rating.AGAIN
    return rating_from_quality(quality_from_score(score))
