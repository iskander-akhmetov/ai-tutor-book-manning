import math

import pytest

from aitutor import bench
from aitutor.bench import (
    ABSTAIN_MARKER,
    ROME_BENCH_PROMPTS,
    BenchResult,
    PriceTable,
    build_messages,
    cost_usd,
    count_tokens,
    keyword_scorer,
    kv_cache_gb,
    run_benchmark,
    summarize,
    to_markdown,
    weights_gb,
)
from aitutor.llm import FakeLLM, LLMResponse


def test_cost_usd_per_million_tokens():
    price = PriceTable(input_per_mtok=0.5, output_per_mtok=1.5)
    assert cost_usd({"prompt_tokens": 1_000_000, "completion_tokens": 0}, price) == pytest.approx(0.5)
    assert cost_usd({"prompt_tokens": 2000, "completion_tokens": 400}, price) == pytest.approx(0.0016)
    assert cost_usd({}, price) == 0.0


def test_count_tokens_word_fallback():
    assert count_tokens("") == 0
    assert count_tokens("Augustus ruled Rome") == math.ceil(1.3 * 3)


def test_count_tokens_falls_back_when_tokenizer_fails(monkeypatch):
    def boom(name):
        raise OSError("offline")

    monkeypatch.setattr(bench, "_load_tokenizer", boom)
    assert count_tokens("one two three four", "some/model") == math.ceil(1.3 * 4)


def test_count_tokens_uses_tokenizer(monkeypatch):
    class Tok:
        def encode(self, text, add_special_tokens=False):
            return list(text)

    monkeypatch.setattr(bench, "_load_tokenizer", lambda name: Tok())
    assert count_tokens("abc", "any") == 3


def test_build_messages_numbers_context():
    msgs = build_messages(ROME_BENCH_PROMPTS[0])
    assert msgs[0]["role"] == "system" and ABSTAIN_MARKER in msgs[0]["content"]
    assert "[1] Augustus" in msgs[1]["content"]
    assert build_messages({"messages": [{"role": "user", "content": "hi"}]}) == [{"role": "user", "content": "hi"}]


def test_keyword_scorer():
    p = ROME_BENCH_PROMPTS[0]
    assert keyword_scorer(p, "From 27 BC to AD 14 [1].") == 1.0
    assert keyword_scorer(p, "From 27 BC.") == 0.5
    assert keyword_scorer(ROME_BENCH_PROMPTS[-1], ABSTAIN_MARKER) == 1.0
    assert keyword_scorer(ROME_BENCH_PROMPTS[-1], "William won.") == 0.0


def test_run_benchmark_with_fake_models():
    good = FakeLLM(responder=lambda m: ABSTAIN_MARKER if "Hastings" in m[-1]["content"]
                   else m[-1]["content"], model="good")
    lazy = FakeLLM(responses=["I am not sure."], model="lazy")
    prices = {"hosted": PriceTable(1.0, 2.0)}
    results = run_benchmark({"local": good, "hosted": lazy}, ROME_BENCH_PROMPTS, prices, scorer=keyword_scorer)
    assert len(results) == 2 * len(ROME_BENCH_PROMPTS)
    assert all(isinstance(r, BenchResult) for r in results)
    local = [r for r in results if r.model == "local"]
    hosted = [r for r in results if r.model == "hosted"]
    assert all(r.cost_usd == 0.0 for r in local)
    assert all(r.cost_usd > 0 for r in hosted)
    assert all(r.prompt_tokens > 0 for r in results)
    rows = {row["model"]: row for row in summarize(results)}
    assert rows["local"]["mean_score"] == 1.0
    assert rows["hosted"]["mean_score"] < rows["local"]["mean_score"]
    assert rows["local"]["n"] == len(ROME_BENCH_PROMPTS)


def test_run_benchmark_records_errors_and_estimates_usage():
    class Broken:
        model = "broken"

        def chat(self, messages, **kw):
            raise ConnectionError("server down")

    class NoUsage:
        model = "nousage"

        def chat(self, messages, **kw):
            return LLMResponse(text="Constantine in 330", model="nousage")

    results = run_benchmark({"b": Broken(), "n": NoUsage()}, ROME_BENCH_PROMPTS[1:2], {}, scorer=keyword_scorer)
    broken, nousage = results
    assert broken.text.startswith("[error]") and broken.score == 0.0
    assert nousage.completion_tokens == count_tokens("Constantine in 330")
    assert nousage.prompt_tokens > 0
    rows = summarize(results)
    assert rows[0]["errors"] == 1 and rows[1]["errors"] == 0


def test_summarize_p95_and_no_scores():
    rs = [BenchResult("m", str(i), float(i), 10, 5, 0.0, "x") for i in range(1, 21)]
    row = summarize(rs)[0]
    assert row["p95_latency_ms"] == 19.0
    assert row["mean_latency_ms"] == pytest.approx(10.5)
    assert row["mean_score"] is None
    assert "| m | 20 |" in to_markdown([row])


def test_memory_estimates():
    assert weights_gb(8, 16) == pytest.approx(16.0)
    assert weights_gb(8, 4) == pytest.approx(4.0)
    per_token = kv_cache_gb(28, 8, 128, 1)
    assert per_token == pytest.approx(114_688 / 1e9)
    assert kv_cache_gb(28, 8, 128, 8192) == pytest.approx(per_token * 8192)


@pytest.mark.models
def test_count_tokens_real_tokenizer():
    n = count_tokens("Augustus ruled Rome from 27 BC to AD 14.", "Qwen/Qwen2.5-0.5B-Instruct")
    assert 5 < n < 30
