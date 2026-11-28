import math

import numpy as np
import pytest

from aitutor.retrieve.base import Retriever, tokenize
from aitutor.retrieve.bm25 import BM25Retriever
from aitutor.retrieve.dense import DenseRetriever, Embedder, HashingEmbedder, e5_prefixes
from aitutor.retrieve.hybrid import HybridRetriever, reciprocal_rank_fusion, weighted_score_fusion
from aitutor.retrieve.metrics import (
    evaluate_retriever, mrr, ndcg_at_k, qrels_from_eval_set, recall_at_k, source_key,
)
from aitutor.types import Chunk, Passage

QRELS = [
    {"question": "When did Odoacer depose Romulus Augustulus?", "relevant": ["wiki-fall-1"]},
    {"question": "Who founded Constantinople on the site of Byzantium?", "relevant": ["gibbon-2-p88"]},
    {"question": "When was Hadrian's Wall begun?", "relevant": ["wiki-hadrian-1"]},
    {"question": "Which emperor ruled from 27 BC to AD 14?", "relevant": ["gibbon-1-p12"]},
]


def _p(cid: str, score: float = 1.0) -> Passage:
    return Passage(chunk=Chunk(id=cid, doc_id="d", text=cid, source="s"), score=score)


def test_tokenize_lowercases_drops_stopwords_keeps_years():
    assert tokenize("When did the Western Empire fall in AD 476?") == ["western", "empire", "fall", "ad", "476"]
    assert tokenize("Hadrian's Wall") == ["hadrian's", "wall"]


def test_bm25_finds_rare_name_first(rome_chunks):
    bm25 = BM25Retriever(rome_chunks)
    hits = bm25.search("Odoacer", k=3)
    assert hits[0].chunk.id == "wiki-fall-1"
    assert hits[0].rank == 1 and hits[0].retriever == "bm25"
    assert len(hits) == 1


def test_bm25_empty_query_and_k(rome_chunks):
    bm25 = BM25Retriever(rome_chunks)
    assert bm25.search("the of and") == []
    assert len(bm25.search("emperor Rome Hadrian Constantine Odoacer", k=2)) == 2


def test_bm25_parameters_change_scores(rome_chunks):
    q = "emperor"
    a = BM25Retriever(rome_chunks, b=0.0).scores(q)
    b = BM25Retriever(rome_chunks, b=1.0).scores(q)
    assert not np.allclose(a, b)


def test_e5_prefixes():
    assert e5_prefixes("intfloat/multilingual-e5-small") == ("query: ", "passage: ")
    assert e5_prefixes("BAAI/bge-m3") == ("", "")
    emb = Embedder("intfloat/multilingual-e5-small")
    assert emb._model is None and emb.query_prefix == "query: "


def test_hashing_embedder_normalised_and_deterministic():
    emb = HashingEmbedder(dim=256)
    v = emb.encode_passages(["Constantine founded Constantinople", "Hadrian built a wall"])
    assert v.shape == (2, 256)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert np.allclose(v, emb.encode_passages(["Constantine founded Constantinople", "Hadrian built a wall"]))
    assert emb.encode_queries([]).shape == (0, 256)


def test_dense_retriever_search(rome_chunks):
    dense = DenseRetriever(rome_chunks, embedder=HashingEmbedder())
    assert isinstance(dense, Retriever)
    hits = dense.search("Who founded Constantinople?", k=2)
    assert hits[0].chunk.id == "gibbon-2-p88"
    assert hits[0].score >= hits[1].score and -1.0 <= hits[0].score <= 1.0 + 1e-6


def test_dense_save_load_roundtrip(rome_chunks, tmp_path):
    dense = DenseRetriever(rome_chunks, embedder=HashingEmbedder(dim=128))
    dense.save(tmp_path / "rome")
    assert (tmp_path / "rome.npy").exists() and (tmp_path / "rome.ids.json").exists()
    loaded = DenseRetriever.load(tmp_path / "rome", list(reversed(rome_chunks)))
    assert [c.id for c in loaded.chunks] == [c.id for c in rome_chunks]
    assert np.allclose(loaded.embeddings, dense.embeddings)
    with pytest.raises(ValueError):
        DenseRetriever.load(tmp_path / "rome", rome_chunks[:2])
    with pytest.raises(ValueError):
        DenseRetriever.load(tmp_path / "rome", rome_chunks, embedder=HashingEmbedder(dim=64))


def test_rrf_rewards_agreement():
    a = [_p("x"), _p("y"), _p("z")]
    b = [_p("y"), _p("w"), _p("x")]
    fused = reciprocal_rank_fusion([a, b], k=60)
    assert [p.chunk.id for p in fused][:2] == ["y", "x"]
    assert math.isclose(fused[0].score, 1 / 62 + 1 / 61)
    assert fused[0].retriever == "rrf" and fused[0].rank == 1
    assert len(reciprocal_rank_fusion([a, b], top_k=2)) == 2


def test_raw_score_sum_is_dominated_by_larger_scale():
    bm25_like = [_p("a", 12.0), _p("b", 2.0)]
    cosine_like = [_p("b", 0.9), _p("a", 0.2)]
    raw = weighted_score_fusion([bm25_like, cosine_like], normalize=False)
    assert raw[0].chunk.id == "a"
    norm = weighted_score_fusion([bm25_like, cosine_like], weights=[1.0, 1.5])
    assert norm[0].chunk.id == "b"


def test_hybrid_retriever(rome_chunks):
    hybrid = HybridRetriever([BM25Retriever(rome_chunks), DenseRetriever(rome_chunks, embedder=HashingEmbedder())])
    hits = hybrid.search("When did Odoacer depose Romulus Augustulus?", k=3)
    assert hits[0].chunk.id == "wiki-fall-1"
    assert len(hits) <= 3


def test_metrics_worked_example():
    retrieved = ["c7", "c2", "c9", "c4", "c1"]
    relevant = {"c2", "c4", "c8"}
    assert recall_at_k(retrieved, relevant, 5) == pytest.approx(2 / 3)
    assert mrr(retrieved, relevant) == pytest.approx(0.5)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(retrieved, relevant, 5) == pytest.approx(dcg / idcg)
    assert mrr(["c0"], relevant) == 0.0 and recall_at_k(retrieved, set(), 5) == 0.0


def test_evaluate_retriever(rome_chunks):
    report = evaluate_retriever(BM25Retriever(rome_chunks), QRELS, k=3)
    assert set(report) == {"recall@3", "mrr", "ndcg@3", "n_queries"}
    assert report["n_queries"] == 4.0
    assert report["recall@3"] >= 0.75 and 0.0 <= report["mrr"] <= 1.0


def test_qrels_from_eval_set(rome_chunks):
    eval_set = [
        {"id": "q1", "question": "Who deposed Romulus Augustulus?", "answer": "Odoacer, in AD 476",
         "sources": ["Fall of the Western Roman Empire"], "type": "who"},
        {"id": "q2", "question": "Who won the 2018 World Cup?", "answer": "France", "sources": [], "type": "out_of_scope"},
    ]
    qrels = qrels_from_eval_set(eval_set, rome_chunks)
    assert qrels == [{"id": "q1", "question": "Who deposed Romulus Augustulus?", "relevant": ["wiki-fall-1"]}]


def test_source_key_matches_citation_and_chunk_spellings():
    assert source_key("Gibbon, The History of the Decline and Fall of the Roman Empire, ch. 36") == "gibbon"
    assert source_key("Gibbon, Decline and Fall, Vol. 1") == "gibbon"
    assert source_key("Wikipedia: Sack of Rome (410)") == "wikipedia: sack of rome (410)"


@pytest.mark.models
def test_real_e5_handles_alias(rome_chunks):
    dense = DenseRetriever(rome_chunks, embedder=Embedder("intfloat/multilingual-e5-small"))
    hits = dense.search("When did Octavian become the first emperor?", k=2)
    assert "gibbon-1-p12" in [p.chunk.id for p in hits]
