"""A small harness that sends the same prompts to several models and compares
quality, latency and cost per answer (Chapter 5).

Every client only needs the ``LLMClient`` protocol from ``aitutor.llm``, so a
local Ollama model, a vLLM server and a hosted API are benchmarked the same way.
"""
from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

from .llm import LLMClient, Message

ABSTAIN_MARKER = "NOT_IN_CORPUS"

BENCH_SYSTEM_PROMPT = (
    "You are a history tutor. Answer the question using only the numbered context. "
    "Cite the context as [1], [2]. If the context does not contain the answer, "
    f"reply with {ABSTAIN_MARKER} and nothing else."
)


@dataclass
class PriceTable:
    input_per_mtok: float
    output_per_mtok: float


@dataclass
class BenchResult:
    model: str
    prompt_id: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    text: str
    score: float | None = None


Scorer = Callable[[dict, str], float]


def cost_usd(usage: dict[str, int], price: PriceTable) -> float:
    """Dollar cost of one call from its token usage and a per-million-token price."""
    tokens_in = usage.get("prompt_tokens", 0)
    tokens_out = usage.get("completion_tokens", 0)
    return (tokens_in * price.input_per_mtok + tokens_out * price.output_per_mtok) / 1_000_000


@lru_cache(maxsize=8)
def _load_tokenizer(name: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def count_tokens(text: str, tokenizer_name: str | None = None) -> int:
    """Token count with a Hugging Face tokenizer, or about 1.3 tokens per word without one."""
    if tokenizer_name:
        try:
            return len(_load_tokenizer(tokenizer_name).encode(text, add_special_tokens=False))
        except Exception:
            pass
    words = len(text.split())
    return math.ceil(1.3 * words) if words else 0


def build_messages(prompt: dict) -> list[Message]:
    """Turn a benchmark prompt into chat messages.

    A prompt has an ``id`` and either ready ``messages`` or a ``question`` with
    an optional ``context`` (list of passages) and ``system`` prompt.
    """
    if "messages" in prompt:
        return list(prompt["messages"])
    context = prompt.get("context") or []
    block = "\n".join(f"[{i}] {p}" for i, p in enumerate(context, 1))
    user = f"Context:\n{block}\n\nQuestion: {prompt['question']}" if block else prompt["question"]
    return [
        {"role": "system", "content": prompt.get("system", BENCH_SYSTEM_PROMPT)},
        {"role": "user", "content": user},
    ]


def keyword_scorer(prompt: dict, text: str) -> float:
    """Share of ``expected`` keywords found in the answer; abstention prompts score 1 or 0."""
    if prompt.get("abstain"):
        return 1.0 if ABSTAIN_MARKER in text else 0.0
    expected = prompt.get("expected") or []
    if not expected:
        return 0.0 if ABSTAIN_MARKER in text else 1.0
    low = text.lower()
    return sum(1 for kw in expected if kw.lower() in low) / len(expected)


def run_benchmark(
    clients: dict[str, LLMClient],
    prompts: list[dict],
    prices: dict[str, PriceTable],
    scorer: Scorer | None = None,
    *,
    temperature: float = 0.0,
    max_tokens: int = 400,
) -> list[BenchResult]:
    """Send every prompt to every client and record latency, tokens, cost and score.

    Clients without an entry in ``prices`` cost 0 (a local model). When a server
    returns no usage, tokens are estimated with ``count_tokens``. A failed call
    is recorded with the error text instead of stopping the whole run.
    """
    results: list[BenchResult] = []
    for name, client in clients.items():
        price = prices.get(name, PriceTable(0.0, 0.0))
        for prompt in prompts:
            messages = build_messages(prompt)
            t0 = time.perf_counter()
            try:
                resp = client.chat(messages, temperature=temperature, max_tokens=max_tokens)
                text, usage = resp.text, dict(resp.usage)
            except Exception as exc:
                text, usage = f"[error] {type(exc).__name__}: {exc}", {"prompt_tokens": 0, "completion_tokens": 0}
            latency = (time.perf_counter() - t0) * 1000
            usage.setdefault("prompt_tokens", sum(count_tokens(m["content"]) for m in messages))
            usage.setdefault("completion_tokens", count_tokens(text))
            failed = text.startswith("[error]")
            results.append(BenchResult(
                model=name,
                prompt_id=str(prompt.get("id", len(results))),
                latency_ms=latency,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
                cost_usd=cost_usd(usage, price),
                text=text,
                score=(0.0 if failed else scorer(prompt, text)) if scorer else None,
            ))
    return results


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def summarize(results: list[BenchResult]) -> list[dict]:
    """One row per model: mean and p95 latency, mean cost, mean score, errors."""
    rows = []
    for model in dict.fromkeys(r.model for r in results):
        rs = [r for r in results if r.model == model]
        latencies = [r.latency_ms for r in rs]
        scores = [r.score for r in rs if r.score is not None]
        rows.append({
            "model": model,
            "n": len(rs),
            "mean_latency_ms": statistics.fmean(latencies),
            "p95_latency_ms": _p95(latencies),
            "mean_prompt_tokens": statistics.fmean(r.prompt_tokens for r in rs),
            "mean_completion_tokens": statistics.fmean(r.completion_tokens for r in rs),
            "mean_cost_usd": statistics.fmean(r.cost_usd for r in rs),
            "mean_score": statistics.fmean(scores) if scores else None,
            "errors": sum(r.text.startswith("[error]") for r in rs),
        })
    return rows


def to_markdown(rows: list[dict]) -> str:
    """Render ``summarize`` output as a Markdown table."""
    head = "| model | n | mean ms | p95 ms | cost/answer $ | score | errors |"
    lines = [head, "|---|---|---|---|---|---|---|"]
    for r in rows:
        score = "-" if r["mean_score"] is None else f"{r['mean_score']:.2f}"
        lines.append(
            f"| {r['model']} | {r['n']} | {r['mean_latency_ms']:.0f} | {r['p95_latency_ms']:.0f} "
            f"| {r['mean_cost_usd']:.6f} | {score} | {r['errors']} |"
        )
    return "\n".join(lines)


def weights_gb(n_params_billion: float, bits_per_weight: float) -> float:
    """Memory for the weights alone: parameters times bytes per parameter, in GB (1e9 bytes)."""
    return n_params_billion * bits_per_weight / 8


def kv_cache_gb(
    n_layers: int, n_kv_heads: int, head_dim: int, context_tokens: int, *, batch: int = 1, bytes_per_value: int = 2
) -> float:
    """KV cache size: keys and values for every layer, KV head and token, in GB (1e9 bytes)."""
    return 2 * n_layers * n_kv_heads * head_dim * context_tokens * batch * bytes_per_value / 1e9


ROME_BENCH_PROMPTS: list[dict] = [
    {
        "id": "augustus-dates",
        "question": "When did Augustus rule Rome?",
        "context": ["Augustus, the first emperor, governed Rome from 27 BC until his death in AD 14."],
        "expected": ["27 BC", "AD 14"],
    },
    {
        "id": "constantinople",
        "question": "Who founded Constantinople, and when?",
        "context": ["Constantine founded Constantinople in AD 330 on the site of Byzantium."],
        "expected": ["Constantine", "330"],
    },
    {
        "id": "fall-476",
        "question": "What happened in AD 476?",
        "context": ["In AD 476 Odoacer deposed Romulus Augustulus, an event traditionally taken as the end "
                    "of the Western Roman Empire."],
        "expected": ["Odoacer", "Romulus Augustulus"],
    },
    {
        "id": "out-of-scope",
        "question": "Who won the Battle of Hastings?",
        "context": ["Hadrian's Wall was begun in AD 122 in the province of Britannia."],
        "abstain": True,
    },
]
