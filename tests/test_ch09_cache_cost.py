import time

import numpy as np
import pytest

from aitutor.cache import (
    ExactCache,
    SemanticCache,
    answer_from_dict,
    answer_to_dict,
    key_terms,
    normalize_query,
    source_caches,
)
from aitutor.cost import Timer, timed_stream
from aitutor.types import Answer, Citation, Passage


class StubEmbedder:
    """Deterministic embedder: bag of lowercased words over a fixed vocabulary."""

    VOCAB = ["when", "who", "did", "constantine", "found", "founded", "constantinople", "die",
             "city", "establish", "augustus", "rule", "emperor", "first"]

    def __init__(self):
        self.calls = 0

    def encode_queries(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), len(self.VOCAB)), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in normalize_query(t).replace("?", "").split():
                if w in self.VOCAB:
                    out[i, self.VOCAB.index(w)] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def answer(rome_chunks):
    return Answer(
        text="Constantine founded Constantinople in AD 330 [1].",
        source="corpus",
        citations=[Citation(marker=1, chunk_id="gibbon-2-p88", source="Constantine", page=88)],
        passages=[Passage(chunk=rome_chunks[2], score=0.9, rank=1, retriever="hybrid")],
        usage={"prompt_tokens": 900, "completion_tokens": 120},
    )


def test_answer_dict_round_trip(answer):
    back = answer_from_dict(answer_to_dict(answer))
    assert back == answer
    assert back.passages[0].chunk.id == "gibbon-2-p88"


def test_exact_key_includes_source_level_and_version():
    c = ExactCache()
    base = c.key("When did Constantine found Constantinople?", "corpus", "novice", "v1")
    assert base == c.key("  when did constantine found  constantinople ", "corpus", "novice", "v1")
    assert base != c.key("When did Constantine found Constantinople?", "model", "novice", "v1")
    assert base != c.key("When did Constantine found Constantinople?", "corpus", "expert", "v1")
    assert base != c.key("When did Constantine found Constantinople?", "corpus", "novice", "v2")


def test_exact_get_set_and_hit_rate(answer):
    c = ExactCache()
    k = c.key("When was Constantinople founded?", "corpus", "intermediate", "v1")
    assert c.get(k) is None
    c.set(k, answer)
    hit = c.get(k)
    assert hit.text == answer.text and hit.meta["cache"] == "exact"
    assert c.hit_rate == 0.5


def test_errors_are_not_cached(answer):
    c = ExactCache()
    answer.meta["error"] = "timeout"
    c.set("k", answer)
    assert len(c) == 0


def test_ttl_expiry(answer):
    c = ExactCache(ttl_s=0.05)
    c.set("k", answer)
    assert c.get("k") is not None
    time.sleep(0.1)
    assert c.get("k") is None
    assert len(c) == 0


@pytest.mark.parametrize("name", ["cache.json", "cache.sqlite"])
def test_persistence_round_trip(tmp_path, answer, name):
    path = tmp_path / name
    c = ExactCache(path)
    k = c.key("When was Constantinople founded?", "corpus", "novice", "v1")
    c.set(k, answer)
    c.close()
    reopened = ExactCache(path)
    got = reopened.get(k)
    assert got is not None and got.citations[0].page == 88
    reopened.close()


def test_source_caches_have_different_ttls(tmp_path):
    caches = source_caches(tmp_path)
    assert caches["corpus"].ttl_s is None
    assert caches["web"].ttl_s < caches["model"].ttl_s
    for c in caches.values():
        c.close()


def test_semantic_hit_for_paraphrase(answer):
    sc = SemanticCache(StubEmbedder(), threshold=0.6)
    sc.set("When did Constantine found Constantinople?", "corpus", "v1", answer)
    hit = sc.get("When did Constantine establish the city of Constantinople?", "corpus", "v1")
    assert hit is not None
    got, score = hit
    assert got.text == answer.text and 0.6 <= score <= 1.0
    assert got.meta["cache"] == "semantic"


def test_semantic_miss_on_other_source_or_version(answer):
    sc = SemanticCache(StubEmbedder(), threshold=0.6)
    sc.set("When did Constantine found Constantinople?", "corpus", "v1", answer)
    assert sc.get("When did Constantine found Constantinople?", "model", "v1") is None
    assert sc.get("When did Constantine found Constantinople?", "corpus", "v2") is None


def test_guard_blocks_similar_but_different_question(answer):
    q1, q2 = "When did Constantine found Constantinople?", "When did Constantine die?"
    emb = StubEmbedder()
    sim = float(emb.encode_queries([q1])[0] @ emb.encode_queries([q2])[0])
    unguarded = SemanticCache(emb, threshold=sim - 0.01, guard=False)
    unguarded.set(q1, "corpus", "v1", answer)
    assert unguarded.get(q2, "corpus", "v1") is not None
    guarded = SemanticCache(emb, threshold=sim - 0.01)
    guarded.set(q1, "corpus", "v1", answer)
    assert guarded.get(q2, "corpus", "v1") is None
    assert guarded.guard_rejections == 1


def test_key_terms():
    assert key_terms("When did Constantine die?") == ("when", frozenset({"constantine"}))
    assert key_terms("Who ruled Rome in 27 BC?")[1] == frozenset({"rome", "27", "bc"})


def test_semantic_does_not_store_abstentions_and_evicts(answer):
    sc = SemanticCache(StubEmbedder(), threshold=0.6, max_items=2)
    sc.set("Who was Odin?", "corpus", "v1", Answer(text="NOT_IN_CORPUS", source="corpus", abstained=True))
    assert len(sc) == 0
    for q in ["When did Augustus rule?", "Who was the first emperor?", "When did Constantine die?"]:
        sc.set(q, "corpus", "v1", answer)
    assert len(sc) == 2
    assert sc.get("When did Augustus rule?", "corpus", "v1") is None


def test_monthly_cost_arithmetic():
    bench = pytest.importorskip("aitutor.bench")
    from aitutor.cost import monthly_cost

    price = bench.PriceTable(input_per_mtok=1.0, output_per_mtok=4.0)
    per_answer = (1000 * 1.0 + 200 * 4.0) / 1_000_000
    assert monthly_cost(30, 2, 1000, 200, price) == pytest.approx(30 * 2 * 30 * per_answer)
    assert monthly_cost(30_000, 2, 1000, 200, price, cache_hit_rate=0.4) == pytest.approx(
        30_000 * 2 * 30 * 0.6 * per_answer
    )
    with pytest.raises(ValueError):
        monthly_cost(30, 2, 1000, 200, price, cache_hit_rate=1.5)


def test_cost_tracker_report():
    bench = pytest.importorskip("aitutor.bench")
    from aitutor.cost import BudgetExceeded, CostTracker

    t = CostTracker(prices={"hosted": bench.PriceTable(input_per_mtok=1.0, output_per_mtok=4.0),
                            "local": bench.PriceTable(input_per_mtok=0.0, output_per_mtok=0.0)}, budget_usd=0.002)
    assert t.add("hosted", {"prompt_tokens": 1000, "completion_tokens": 200}) == pytest.approx(0.0018)
    t.add("local", {"prompt_tokens": 800, "completion_tokens": 150})
    t.add_cache_hit()
    r = t.report()
    assert r["answers"] == 3 and r["cache_hits"] == 1
    assert r["by_model"]["hosted"]["calls"] == 1
    assert r["usd_per_answer"] == pytest.approx(0.0006)
    t.check_budget()
    t.add("hosted", {"prompt_tokens": 1000, "completion_tokens": 0})
    with pytest.raises(BudgetExceeded):
        t.check_budget()
    with pytest.raises(KeyError):
        t.add("unknown", {"prompt_tokens": 1})


def test_timer_stages_and_stream():
    timer = Timer()
    with timer:
        with timer.stage("retrieve"):
            time.sleep(0.01)
        with timer.stage("rerank"):
            pass
        with timer.stage("retrieve"):
            time.sleep(0.01)
        out = "".join(timed_stream(iter(["Constantine ", "founded ", "it"]), timer))
    assert out == "Constantine founded it"
    assert list(timer.stages) == ["retrieve", "rerank", "generate"]
    assert timer.stages["retrieve"] >= 15
    assert len(timer.spans) == 4
    assert "first_token" in timer.marks and timer.marks["first_token"] <= timer.total_ms
    assert sum(row["share"] for row in timer.report()) == pytest.approx(1.0, abs=0.01)
