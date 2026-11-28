"""Cost and latency accounting: per-answer cost, monthly projections, stage timers."""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Iterator

if TYPE_CHECKING:
    from .bench import PriceTable


def answer_cost(prompt_tokens: int, completion_tokens: int, price: "PriceTable") -> float:
    """US dollars for one call, from per-million-token prices."""
    return (prompt_tokens * price.input_per_mtok + completion_tokens * price.output_per_mtok) / 1_000_000


def monthly_cost(
    learners: int,
    questions_per_learner_per_day: float,
    tokens_in: int,
    tokens_out: int,
    price: "PriceTable",
    cache_hit_rate: float = 0.0,
    days: int = 30,
) -> float:
    """Projected model spend for a month; cache hits are treated as free."""
    if not 0.0 <= cache_hit_rate <= 1.0:
        raise ValueError("cache_hit_rate must be in [0, 1]")
    questions = learners * questions_per_learner_per_day * days
    return questions * (1.0 - cache_hit_rate) * answer_cost(tokens_in, tokens_out, price)


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class CostTracker:
    """Accumulates usage and spend per model; ``report()`` feeds the cost dashboard."""

    prices: dict[str, "PriceTable"]
    budget_usd: float | None = None
    records: list[dict] = field(default_factory=list)

    def add(self, model: str, usage: dict[str, int]) -> float:
        if model not in self.prices:
            raise KeyError(f"no price for model {model!r}; add a PriceTable (0, 0) for local models")
        p_in, p_out = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        cost = answer_cost(p_in, p_out, self.prices[model])
        record = {"model": model, "prompt_tokens": p_in, "completion_tokens": p_out}
        self.records.append({**record, "cost_usd": cost, "cached": False})
        return cost

    def add_cache_hit(self, model: str = "cache") -> None:
        self.records.append({"model": model, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "cached": True})

    @property
    def total_usd(self) -> float:
        return sum(r["cost_usd"] for r in self.records)

    def check_budget(self) -> None:
        if self.budget_usd is not None and self.total_usd >= self.budget_usd:
            raise BudgetExceeded(f"spent ${self.total_usd:.4f} of ${self.budget_usd:.2f}")

    def report(self) -> dict:
        n = len(self.records)
        hits = sum(r["cached"] for r in self.records)
        by_model: dict[str, dict] = {}
        for r in self.records:
            if r["cached"]:
                continue
            m = by_model.setdefault(r["model"], {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0})
            m["calls"] += 1
            m["prompt_tokens"] += r["prompt_tokens"]
            m["completion_tokens"] += r["completion_tokens"]
            m["cost_usd"] += r["cost_usd"]
        for m in by_model.values():
            m["usd_per_call"] = m["cost_usd"] / m["calls"]
        total = self.total_usd
        return {
            "answers": n,
            "cache_hits": hits,
            "cache_hit_rate": hits / n if n else 0.0,
            "total_usd": total,
            "usd_per_answer": total / n if n else 0.0,
            "by_model": by_model,
            "budget_usd": self.budget_usd,
            "budget_used": total / self.budget_usd if self.budget_usd else None,
        }


class Timer:
    """Collects wall-clock time per pipeline stage, in milliseconds.

    >>> timer = Timer()
    >>> with timer.stage("retrieve"):
    ...     pass
    """

    def __init__(self) -> None:
        self.t0 = time.perf_counter()
        self.stages: dict[str, float] = {}
        self.spans: list[tuple[str, float, float]] = []
        self.marks: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            end = time.perf_counter()
            ms = (end - start) * 1000
            self.stages[name] = self.stages.get(name, 0.0) + ms
            self.spans.append((name, (start - self.t0) * 1000, ms))

    def mark(self, name: str) -> None:
        self.marks[name] = (time.perf_counter() - self.t0) * 1000

    def __enter__(self) -> "Timer":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.mark("total")

    @property
    def total_ms(self) -> float:
        return self.marks.get("total", sum(self.stages.values()))

    def report(self) -> list[dict]:
        total = sum(self.stages.values()) or 1.0
        return [{"stage": s, "ms": round(ms, 2), "share": round(ms / total, 3)} for s, ms in self.stages.items()]


def timed_stream(tokens: Iterable[str], timer: Timer, name: str = "generate") -> Iterator[str]:
    """Pass a token stream through, recording time to first token and full generation time."""
    with timer.stage(name):
        first = True
        for tok in tokens:
            if first:
                timer.mark("first_token")
                first = False
            yield tok
