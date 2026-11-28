"""Checks for the Chapter 1 evaluation set (eval_sets/rome_en.jsonl)."""
import json
import re
from collections import Counter
from pathlib import Path

import pytest

EVAL_PATH = Path(__file__).resolve().parents[1] / "eval_sets" / "rome_en.jsonl"
FIELDS = {"id", "question", "answer", "sources", "type", "level"}
TYPES = {"fact", "date", "who", "compare", "why", "out_of_scope"}
LEVELS = {"novice", "intermediate", "expert"}


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    with EVAL_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_fifty_questions(rows):
    assert len(rows) == 50


def test_schema(rows):
    for r in rows:
        assert set(r) == FIELDS, r.get("id")
        assert re.fullmatch(r"q\d{3}", r["id"])
        assert isinstance(r["question"], str) and r["question"].rstrip()[-1:] in {"?", "."}
        assert isinstance(r["answer"], str) and len(r["answer"].split()) >= 2
        assert isinstance(r["sources"], list) and r["sources"]
        assert all(isinstance(s, str) and s.strip() for s in r["sources"])
        assert r["type"] in TYPES
        assert r["level"] in LEVELS


def test_unique_ids_and_questions(rows):
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["question"].lower() for r in rows}) == len(rows)


def test_type_and_level_mix(rows):
    types = Counter(r["type"] for r in rows)
    levels = Counter(r["level"] for r in rows)
    assert types["out_of_scope"] >= 6
    assert all(types[t] >= 3 for t in TYPES)
    assert all(levels[lvl] >= 5 for lvl in LEVELS)


def test_sources_name_gibbon_or_wikipedia(rows):
    for r in rows:
        assert all(s.startswith(("Gibbon", "Wikipedia:")) for s in r["sources"]), r["id"]


def test_out_of_scope_not_sourced_from_gibbon(rows):
    for r in rows:
        if r["type"] == "out_of_scope":
            assert not any(s.startswith("Gibbon") for s in r["sources"]), r["id"]
