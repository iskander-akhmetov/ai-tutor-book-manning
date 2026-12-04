import numpy as np
import pytest

from aitutor.compress import (
    CompressedContext,
    abstractive_compress,
    compression_stats,
    greedy_coverage_summary,
    hierarchical_compress,
    mmr_select,
    query_focused_summary,
    regex_split_sentences,
    split_sentences,
)
from aitutor.llm import FakeLLM
from aitutor.types import Chunk, Passage

LONG_TEXT = (
    "Constantine was proclaimed emperor by his troops at York in AD 306. "
    "He defeated Maxentius at the Milvian Bridge in AD 312. "
    "Constantine founded Constantinople in AD 330 on the site of Byzantium. "
    "The new capital was built with monuments taken from many cities. "
    "Its walls were extended by later emperors. "
    "Constantine died in AD 337 near Nicomedia. "
    "The weather in Britain was often cold and wet. "
    "Many soldiers served on the northern frontier for decades. "
    "Byzantium had been a Greek colony long before Constantine. "
    "The city remained the capital of the Eastern Roman Empire until 1453."
)


def passages_from(chunks: list[Chunk]) -> list[Passage]:
    return [Passage(chunk=c, score=1.0 / (i + 1), rank=i + 1) for i, c in enumerate(chunks)]


def test_split_sentences_basic():
    sents = split_sentences(LONG_TEXT)
    assert len(sents) == 10
    assert sents[2].startswith("Constantine founded Constantinople")


def test_regex_fallback_keeps_abbreviations():
    text = "Gibbon cites Dr. Johnson on p. 12 of vol. 1. Then he moves on. Augustus died in AD 14."
    assert regex_split_sentences(text) == [
        "Gibbon cites Dr. Johnson on p. 12 of vol. 1.",
        "Then he moves on.",
        "Augustus died in AD 14.",
    ]


def test_split_sentences_without_punkt(monkeypatch):
    import nltk.tokenize

    def missing(*args, **kwargs):
        raise LookupError("punkt not installed")

    monkeypatch.setattr(nltk.tokenize, "sent_tokenize", missing)
    assert len(split_sentences(LONG_TEXT)) == 10


def test_split_sentences_empty():
    assert split_sentences("   ") == []


def test_query_focused_summary_prefers_query_sentence():
    out = query_focused_summary(LONG_TEXT, "When was Constantinople founded?", ratio=0.1)
    assert out == ["Constantine founded Constantinople in AD 330 on the site of Byzantium."]


def test_query_focused_summary_keeps_text_order_and_ratio():
    sents = split_sentences(LONG_TEXT)
    out = query_focused_summary(LONG_TEXT, "Constantine emperor", ratio=0.3)
    assert len(out) == 3
    assert [sents.index(s) for s in out] == sorted(sents.index(s) for s in out)


def test_mmr_skips_duplicates():
    vecs = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    picked = mmr_select(np.array([1.0, 0.99, 0.6]), vecs, [5, 5, 5], max_items=2, lambda_=0.5)
    assert picked == [0, 2]


def test_hierarchical_compress_preserves_provenance(rome_chunks):
    ctx = hierarchical_compress(passages_from(rome_chunks), "When did the Western Roman Empire end?", ratio=0.5)
    assert isinstance(ctx, CompressedContext)
    texts = {c.id: c.text for c in rome_chunks}
    assert ctx.sentences
    for sentence, chunk_id in ctx.sentences:
        assert chunk_id in texts
        assert sentence in texts[chunk_id]
    assert "wiki-fall-1" in ctx.chunk_ids


def test_hierarchical_compress_respects_word_budget(rome_chunks):
    for budget in (5, 20, 40, 400):
        ctx = hierarchical_compress(passages_from(rome_chunks), "Roman emperor", ratio=1.0, max_words=budget)
        assert ctx.n_words <= budget
    assert hierarchical_compress(passages_from(rome_chunks), "Roman emperor", max_words=400).n_words > 0


def test_hierarchical_compress_deterministic(rome_chunks):
    p = passages_from(rome_chunks)
    a = hierarchical_compress(p, "Who founded Constantinople?", max_words=40)
    b = hierarchical_compress(p, "Who founded Constantinople?", max_words=40)
    assert a.sentences == b.sentences


def test_hierarchical_compress_removes_overlap_duplicates(rome_chunks):
    dup = Chunk(id="gibbon-2-p89", doc_id="gibbon-2", text=rome_chunks[2].text, source="Constantine", page=89)
    ctx = hierarchical_compress(passages_from(rome_chunks + [dup]), "Constantinople", ratio=1.0)
    founded = [s for s, _ in ctx.sentences if "founded Constantinople" in s]
    assert len(founded) == 1


def test_render_numbers_and_sources(rome_chunks):
    by_id = {c.id: c for c in rome_chunks}
    ctx = CompressedContext([(rome_chunks[0].text.split(". ")[0] + ".", "gibbon-1-p12"), (rome_chunks[3].text, "wiki-fall-1")])
    lines = ctx.render(by_id).splitlines()
    assert lines[0].startswith("[1] (Augustus, p. 12) Augustus, the first emperor")
    assert lines[1].startswith("[2] (Fall of the Western Roman Empire) In AD 476")


def test_empty_inputs():
    assert hierarchical_compress([], "anything").sentences == []
    assert CompressedContext().render({}) == ""


def test_greedy_coverage_budget():
    out = greedy_coverage_summary(LONG_TEXT, max_words=30)
    assert out and sum(len(s.split()) for s in out) <= 30


def test_abstractive_compress_drops_untagged_lines(rome_chunks):
    reply = (
        "Odoacer deposed Romulus Augustulus in AD 476. [wiki-fall-1]\n"
        "Rome fell because of lead pipes.\n"
        "Constantine founded Constantinople. [no-such-chunk]"
    )
    ctx = abstractive_compress(passages_from(rome_chunks), "When did Rome fall?", FakeLLM(responses=[reply]))
    assert ctx.sentences == [("Odoacer deposed Romulus Augustulus in AD 476.", "wiki-fall-1")]
    assert ctx.meta["dropped_lines"] == 2


def test_compression_stats(rome_chunks):
    p = passages_from(rome_chunks)
    s = compression_stats("Odoacer deposed Romulus Augustulus in AD 476.", p, reference="AD 476", must_contain=("476", "410"))
    assert s["words_out"] == 7 and 0 < s["saving"] < 1
    assert s["rouge1_recall"] == 1.0 and s["support"] == 0.5


@pytest.mark.parametrize("ratio", [0.1, 0.5, 1.0])
def test_ratio_never_returns_empty(ratio):
    assert query_focused_summary(LONG_TEXT, "", ratio=ratio)
