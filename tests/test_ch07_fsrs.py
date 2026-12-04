import math
from datetime import datetime, timedelta, timezone

import pytest

from aitutor.tutor.fsrs import (
    DEFAULT_WEIGHTS,
    FACTOR,
    FSRSCard,
    Rating,
    fsrs_update,
    next_interval,
    retrievability,
    rating_from_quality,
    rating_from_score,
)

T0 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)


def test_first_review_uses_initial_weights():
    for rating in Rating:
        card = fsrs_update(FSRSCard("ana", "q1", due=T0), rating, now=T0)
        assert card.stability == pytest.approx(DEFAULT_WEIGHTS[rating - 1])
        assert 1.0 <= card.difficulty <= 10.0
    good = fsrs_update(FSRSCard("ana", "q1"), Rating.GOOD, now=T0)
    assert good.difficulty == pytest.approx(7.1949 - math.exp(0.5345 * 2) + 1)
    assert (good.interval_days, good.due) == (3, T0 + timedelta(days=3))


def test_forgetting_curve_and_interval():
    assert FACTOR == pytest.approx(19 / 81)
    assert retrievability(10.0, 10.0) == pytest.approx(0.9)
    assert retrievability(0.0, 10.0) == 1.0
    assert next_interval(10.0) == 10
    assert next_interval(10.0, desired_retention=0.8) > 10 > next_interval(10.0, desired_retention=0.95)
    assert next_interval(0.01) == 1


def test_matches_py_fsrs_reference_state():
    card, now = FSRSCard("ana", "q1", due=T0), T0
    for rating, gap in zip([1, 3, 3, 3, 3, 3, 3], [0, 0, 0, 1, 3, 8, 21]):
        now += timedelta(days=gap)
        card = fsrs_update(card, Rating(rating), now=now)
    assert round(card.stability) == 49
    assert round(card.difficulty, 4) == 7.0866


def test_sm2_worked_example_under_fsrs():
    card, now, seen = FSRSCard("ana", "q-odoacer", due=T0), T0, []
    for q in [5, 5, 4, 3, 2, 4, 4, 5]:
        card = fsrs_update(card, rating_from_quality(q), now=now)
        seen.append(card.interval_days)
        now = card.due
    assert seen == [16, 150, 519, 773, 13, 39, 109, 623]
    assert card.lapses == 1


def test_lapse_lowers_stability_and_difficulty_stays_bounded():
    card, now = FSRSCard("ana", "q-odoacer", due=T0), T0
    for rating in [3, 3, 3, 2]:
        card = fsrs_update(card, Rating(rating), now=now)
        now = card.due
    before = card
    after = fsrs_update(before, Rating.AGAIN, now=now)
    assert after.stability < before.stability
    assert after.difficulty > before.difficulty
    assert (after.repetitions, after.lapses) == (0, 1)
    for rating in [1] * 20 + [4] * 20:
        card = fsrs_update(card, Rating(rating), now=now)
        assert 1.0 <= card.difficulty <= 10.0
        now = card.due


def test_rating_from_quality_and_score():
    assert [rating_from_quality(q) for q in range(6)] == [Rating.AGAIN] * 3 + [Rating.HARD, Rating.GOOD, Rating.EASY]
    assert [rating_from_score(s) for s in (0.0, 0.49, 0.6, 0.8, 1.0)] == [
        Rating.AGAIN, Rating.AGAIN, Rating.HARD, Rating.GOOD, Rating.EASY]
    assert (rating_from_score(True), rating_from_score(False)) == (Rating.GOOD, Rating.AGAIN)
    with pytest.raises(ValueError):
        rating_from_quality(6)
