"""Loading and checking evaluation sets stored as JSON Lines."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

REQUIRED_KEYS = ("id", "question", "type")
QUESTION_TYPES = {"fact", "date", "who", "compare", "why", "out_of_scope"}
LEVELS = {"novice", "intermediate", "expert"}


def load_eval_set(path: str | Path) -> list[dict]:
    """Read one question per line; skip blank lines and ``#`` comments; fail loudly on bad rows."""
    items: list[dict] = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{lineno}: invalid JSON ({e.msg})") from e
        missing = [k for k in REQUIRED_KEYS if not item.get(k)]
        if missing:
            raise ValueError(f"{path}:{lineno}: missing {', '.join(missing)}")
        if item["type"] not in QUESTION_TYPES:
            raise ValueError(f"{path}:{lineno}: unknown type {item['type']!r}")
        item.setdefault("answer", "")
        item.setdefault("sources", [])
        item.setdefault("level", "intermediate")
        items.append(item)
    dupes = [i for i, n in Counter(it["id"] for it in items).items() if n > 1]
    if dupes:
        raise ValueError(f"{path}: duplicate ids {dupes}")
    return items


def should_abstain(item: dict) -> bool:
    """A question the corpus cannot answer: the right behaviour is to say so."""
    return item.get("type") == "out_of_scope"


def describe(items: list[dict]) -> dict[str, dict[str, int]]:
    """Counts by question type and level, to spot an unbalanced set before running it."""
    return {
        "type": dict(Counter(it["type"] for it in items)),
        "level": dict(Counter(it.get("level", "intermediate") for it in items)),
    }
