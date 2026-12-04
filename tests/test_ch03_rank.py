import json

import numpy as np
import pytest

from aitutor.llm import FakeLLM
from aitutor.retrieve.centrality import (
    boost_with_centrality,
    centrality_scores,
    course_centrality,
    similarity_graph,
)
from aitutor.retrieve.entities import (
    Entity,
    EntityIndex,
    RoutedRetriever,
    entity_communities,
    extract_entities,
    extract_years,
    route_question,
    summarize_community,
)
from aitutor.retrieve.rerank import CrossEncoderReranker, LexicalOverlapReranker
from aitutor.types import Chunk, Passage


def as_passages(chunks, retriever="first"):
    return [Passage(c, 1.0 - 0.1 * i, i + 1, retriever) for i, c in enumerate(chunks)]


class ListRetriever:
    """First-stage stand-in: returns the chunks in a fixed order."""

    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, k=10):
        return as_passages(self.chunks[:k])


@pytest.mark.parametrize(
    "text, expected",
    [
        ("27 BC", [-27]),
        ("AD 476", [476]),
        ("Constantinople was founded in 330.", [330]),
        ("Augustus ruled from 27 BC until his death in AD 14.", [-27, 14]),
        ("The First Punic War (264–241 BC) was fought over Sicily.", [-264, -241]),
        ("Caesar was killed in 44 B.C. in Rome.", [-44]),
        ("Rome was sacked in 410, and again in 455.", [410, 455]),
        ("He led 1000 soldiers in 1000 ships.", []),
        ("Mehmed II took the city in 1453 CE.", [1453]),
    ],
)
def test_extract_years(text, expected):
    assert extract_years(text) == expected


def test_lexical_reranker_moves_best_passage_up(rome_chunks):
    passages = as_passages(rome_chunks)
    out = LexicalOverlapReranker().rerank("When was Hadrian's Wall begun?", passages, top_k=3)
    assert [p.rank for p in out] == [1, 2, 3]
    assert out[0].chunk.id == "wiki-hadrian-1"
    assert out[0].retriever.endswith(">lex")
    assert passages[0].rank == 1 and passages[0].retriever == "first"


def test_lexical_reranker_handles_empty_inputs():
    r = LexicalOverlapReranker()
    assert r.rerank("anything", [], top_k=3) == []
    assert len(r.score("the of and", ["Rome"])) == 1


def test_cross_encoder_is_lazy_and_uses_model_scores(rome_chunks):
    class FakeCrossEncoder:
        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            return [1.0 if "Odoacer" in text else 0.0 for _, text in pairs]

    r = CrossEncoderReranker("some/model", max_candidates=4)
    assert r._model is None
    r._model = FakeCrossEncoder()
    out = r.rerank("Who deposed Romulus Augustulus?", as_passages(rome_chunks), top_k=2)
    assert out[0].chunk.id == "wiki-fall-1"
    assert len(out) == 2 and r.last_latency_ms >= 0


def test_cross_encoder_respects_max_candidates(rome_chunks):
    class Recorder:
        n = 0

        def predict(self, pairs, **kw):
            Recorder.n = len(pairs)
            return [0.0] * len(pairs)

    r = CrossEncoderReranker("x", max_candidates=2)
    r._model = Recorder()
    r.rerank("q", as_passages(rome_chunks), top_k=5)
    assert Recorder.n == 2


def star_embeddings():
    hub = np.array([1.0, 1.0, 1.0, 0.0])
    leaves = [np.array([1.0, 0.2, 0.0, 0.0]), np.array([0.0, 1.0, 0.2, 0.0]), np.array([0.2, 0.0, 1.0, 0.0])]
    loner = np.array([0.0, 0.0, 0.0, 1.0])
    return np.vstack([hub, *leaves, loner]), ["hub", "a", "b", "c", "loner"]


def test_similarity_graph_threshold():
    emb, ids = star_embeddings()
    g = similarity_graph(emb, ids, threshold=0.5)
    assert set(g.nodes) == set(ids)
    assert {"a", "b", "c"} <= set(g["hub"])
    assert g.degree("loner") == 0
    assert all(0.5 <= d["weight"] <= 1.0 for _, _, d in g.edges(data=True))


def test_similarity_graph_max_neighbors():
    emb, ids = star_embeddings()
    g = similarity_graph(emb, ids, threshold=0.0, max_neighbors=1)
    assert max(dict(g.degree).values()) <= 4
    with pytest.raises(ValueError):
        similarity_graph(emb, ids[:2])


def test_centrality_prefers_hub():
    emb, ids = star_embeddings()
    scores = centrality_scores(emb, ids, threshold=0.5)
    assert max(scores, key=scores.get) == "hub"
    assert scores["hub"] == pytest.approx(1.0)
    assert scores["loner"] < scores["a"]


def test_course_centrality_lower_is_more_central():
    emb, ids = star_embeddings()
    s = course_centrality(emb, ids)
    assert min(s, key=s.get) == "hub" and max(s, key=s.get) == "loner"


def test_boost_with_centrality(rome_chunks):
    passages = as_passages(rome_chunks[:3])
    scores = {"gibbon-2-p88": 1.0, "gibbon-1-p12": 0.0, "gibbon-1-p45": 0.0}
    same = boost_with_centrality(passages, scores, alpha=0.0)
    assert [p.chunk.id for p in same] == [p.chunk.id for p in passages]
    moved = boost_with_centrality(passages, scores, alpha=0.9)
    assert moved[0].chunk.id == "gibbon-2-p88" and moved[0].rank == 1
    assert boost_with_centrality([], scores) == []


def test_extract_entities_and_aliases(rome_chunks):
    extra = Chunk("x-1", "x", "Octavian defeated Antony at Actium in 31 BC.", "Notes")
    ents = {e.name: e for e in extract_entities(rome_chunks + [extra])}
    assert isinstance(ents["Augustus"], Entity)
    assert set(ents["Augustus"].chunk_ids) == {"gibbon-1-p12", "x-1"}
    assert -31 in ents["Augustus"].years and -27 in ents["Augustus"].years
    assert ents["Constantine"].kind == "person"
    assert ents["Western Roman Empire"].kind == "polity"
    assert "Octavian" not in ents and "In" not in ents


def test_entity_index_lookup_and_timeline(rome_chunks):
    idx = EntityIndex(rome_chunks)
    assert [c.id for c in idx.lookup("Octavian")] == ["gibbon-1-p12"]
    assert [c.id for c in idx.lookup("aurelius")] == ["gibbon-1-p45"]
    assert idx.lookup("Cleopatra") == []
    years = [y for y, _, _ in idx.timeline()]
    assert years == sorted(years) and years[0] == -27 and 476 in years
    assert [y for y, _, _ in idx.timeline("Constantine")] == [330]
    assert idx.timeline("Cleopatra") == []
    assert {y for y, _, _ in idx.between(100, 400)} == {122, 330}
    assert idx.find_in("when did octavian die, and what did constantine found?") == ["Augustus", "Constantine"]


def test_cooccurrence_graph_and_communities(rome_chunks):
    idx = EntityIndex(rome_chunks)
    g = idx.cooccurrence_graph()
    assert g.has_edge("Constantine", "Constantinople")
    assert not g.has_edge("Constantine", "Odoacer")
    assert ("Constantinople", 1) in idx.related("Constantine")
    comms = entity_communities(idx)
    assert any({"Constantine", "Byzantium"} <= set(c) for c in comms)


def test_llm_pass_adds_aliases_and_drops_hallucinations(rome_chunks):
    def responder(messages):
        text = messages[-1]["content"]
        ents = [{"name": "Augustus", "kind": "person", "aliases": ["Princeps"]}] if "Augustus" in text else []
        ents.append({"name": "Cleopatra", "kind": "person", "aliases": []})
        return json.dumps({"entities": ents})

    llm = FakeLLM(responder=responder)
    extra = Chunk("x-2", "x", "The Princeps reorganised the provinces.", "Notes")
    idx = EntityIndex(rome_chunks + [extra], llm=llm)
    assert len(llm.calls) == 6
    assert "x-2" in idx.entities["Augustus"].chunk_ids
    assert "Cleopatra" not in idx.entities


def test_llm_pass_survives_bad_json(rome_chunks):
    ents = extract_entities(rome_chunks, llm=FakeLLM(responses=["not json"]))
    assert any(e.name == "Augustus" for e in ents)


def test_summarize_community_uses_dated_sentences(rome_chunks):
    idx = EntityIndex(rome_chunks)
    llm = FakeLLM(responses=["Constantine founded Constantinople [1]."])
    text = summarize_community(idx, ["Constantine", "Byzantium"], llm)
    assert text.startswith("Constantine")
    assert "(330)" in llm.calls[0][0]["content"]
    idx2 = EntityIndex(rome_chunks)
    summarize_community(idx2, ["Augustus"], llm)
    assert llm.calls[1][0]["content"].count("governed Rome") == 1


@pytest.mark.parametrize(
    "q, expected",
    [
        ("When did Odoacer depose Romulus Augustulus?", "when"),
        ("In what year was Constantinople founded?", "when"),
        ("Who founded Constantinople?", "who"),
        ("Which emperor built a wall in Britannia?", "who"),
        ("Compare Augustus and Constantine as founders.", "compare"),
        ("How did Hadrian differ from Trajan?", "compare"),
        ("Why did the Western Roman Empire fall?", "why"),
        ("What is Hadrian's Wall?", "fact"),
    ],
)
def test_route_question(q, expected):
    assert route_question(q) == expected


def test_routed_retriever_compare_covers_both_entities(rome_chunks):
    idx = EntityIndex(rome_chunks)
    order = [rome_chunks[i] for i in (1, 3, 4, 0, 2)]
    rr = RoutedRetriever(ListRetriever(order), idx, fetch_k=2)
    out = rr.search("Compare Augustus and Constantine", k=2)
    assert rr.last_route == "compare"
    assert {p.chunk.id for p in out} == {"gibbon-1-p12", "gibbon-2-p88"}
    assert [p.rank for p in out] == [1, 2]


def test_routed_retriever_adds_entity_chunks_for_when(rome_chunks):
    idx = EntityIndex(rome_chunks)
    rr = RoutedRetriever(ListRetriever(rome_chunks[1:3]), idx, reranker=LexicalOverlapReranker(), fetch_k=2)
    out = rr.search("When did Odoacer depose Romulus Augustulus?", k=2)
    assert rr.last_route == "when"
    assert out[0].chunk.id == "wiki-fall-1"


def test_routed_retriever_why_uses_centrality(rome_chunks):
    idx = EntityIndex(rome_chunks)
    cent = {c.id: 0.0 for c in rome_chunks} | {"wiki-hadrian-1": 1.0}
    rr = RoutedRetriever(ListRetriever(rome_chunks), idx, centrality=cent, alpha=0.9)
    out = rr.search("Why did the empire need walls?", k=5)
    assert rr.last_route == "why" and out[0].chunk.id == "wiki-hadrian-1"


@pytest.mark.models
def test_real_cross_encoder_ranks_answer_first(rome_chunks):
    r = CrossEncoderReranker("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    out = r.rerank("Who deposed Romulus Augustulus?", as_passages(rome_chunks), top_k=3)
    assert out[0].chunk.id == "wiki-fall-1"
