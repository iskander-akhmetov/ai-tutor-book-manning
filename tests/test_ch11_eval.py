import json
import math

import pytest

from aitutor.eval.datasets import describe, load_eval_set, should_abstain
from aitutor.eval.judge import JUDGE_PROMPT, LLMJudge, parse_judgement
from aitutor.eval.metrics import (
    abstention_accuracy, citation_precision, quiz_quality, rouge_l, rouge_l_prf, source_key, token_f1,
    token_recall,
)
from aitutor.eval.runner import (
    DEFAULT_THRESHOLDS, EvalReport, check_thresholds, run_suite, thresholds_for_source,
)
from aitutor.llm import FakeLLM
from aitutor.types import Answer, Citation, Passage

EVAL_SET = [
    {"id": "q001", "question": "When did Constantine found Constantinople?", "answer": "In AD 330.",
     "sources": ["gibbon-2-p88"], "type": "date", "level": "novice"},
    {"id": "q002", "question": "Who deposed Romulus Augustulus?", "answer": "Odoacer, in AD 476.",
     "sources": ["wiki-fall-1"], "type": "who", "level": "novice"},
    {"id": "q003", "question": "When was Hadrian's Wall begun?", "answer": "AD 122",
     "sources": ["wiki-hadrian-1"], "type": "date", "level": "intermediate"},
    {"id": "q004", "question": "Who won the 2022 football World Cup?", "answer": "",
     "sources": [], "type": "out_of_scope", "level": "novice"},
    {"id": "q005", "question": "What is the boiling point of water on Mars?", "answer": "",
     "sources": [], "type": "out_of_scope", "level": "expert"},
    {"id": "q006", "question": "Who was the first Roman emperor?", "answer": "Augustus",
     "sources": ["Wikipedia: Augustus"], "type": "who", "level": "novice"},
]


# --- metrics ---------------------------------------------------------------

def test_rouge_l_matches_known_example():
    # Same pair as the course notebook; rouge-score reported F1 0.8889 for ROUGE-L.
    p, r, f = rouge_l_prf("The quick brown fox leaps over the lazy dog.", "The quick brown fox jumps over the lazy dog.")
    assert p == pytest.approx(8 / 9) and r == pytest.approx(8 / 9) and f == pytest.approx(8 / 9)


def test_rouge_l_respects_order():
    assert rouge_l("Odoacer deposed Romulus", "Odoacer deposed Romulus") == 1.0
    assert rouge_l("Romulus deposed Odoacer", "Odoacer deposed Romulus") == pytest.approx(1 / 3)
    assert rouge_l("", "Odoacer") == 0.0


def test_token_f1_squad_style():
    assert token_f1("The Odoacer!", "odoacer") == 1.0
    assert token_f1("AD 476", "476") == pytest.approx(2 / 3)
    assert token_f1("Nero", "Odoacer") == 0.0
    assert token_f1("", "") == 1.0
    assert token_f1("Odoacer [1][2].", "Odoacer") == 1.0


def test_token_recall_is_kind_to_long_answers():
    long = "Constantinople was founded by Constantine in AD 330 on the site of the Greek city of Byzantium."
    assert token_recall(long, "AD 330") == 1.0
    assert token_f1(long, "AD 330") < 0.3


def test_citation_precision_matches_ids_and_titles(rome_chunks):
    answer = Answer(text="x [1][2]", source="corpus", citations=[
        Citation(marker=1, chunk_id="gibbon-2-p88", source="Constantine", page=88),
        Citation(marker=2, chunk_id="wiki-hadrian-1", source="Hadrian's Wall"),
    ])
    assert citation_precision(answer, {"gibbon-2-p88"}) == 0.5
    assert citation_precision(answer, {"Constantine", "hadrian's wall"}) == 1.0
    assert citation_precision(Answer(text="no cites", source="corpus"), {"gibbon-2-p88"}) == 0.0


def test_source_key_matches_eval_set_conventions():
    gold = {"Wikipedia: Hadrian's Wall", "Gibbon, The History of the Decline and Fall of the Roman Empire, ch. 13"}
    web = Answer("x [1]", "web", citations=[
        Citation(1, None, "Hadrian's Wall - Wikipedia", url="https://en.wikipedia.org/wiki/Hadrian%27s_Wall")])
    assert citation_precision(web, gold) == 1.0
    gibbon = Answer("x [1]", "corpus", citations=[
        Citation(1, "g-1-5", "The History of the Decline and Fall of the Roman Empire \u2014 Volume 1")])
    assert citation_precision(gibbon, gold) == 1.0
    assert source_key("Wikipedia: Hadrian") != source_key("Hadrian's Wall")
    assert source_key("Wikipedia: Constantine XI Palaiologos") == "constantine xi palaiologos"


def test_abstention_accuracy():
    answers = [Answer("a", "corpus"), Answer("", "corpus", abstained=True),
               Answer("", "corpus", abstained=True), Answer("b", "corpus")]
    m = abstention_accuracy(answers, [False, True, False, True])
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["accuracy"] == 0.5 and m["false_abstention_rate"] == 0.5
    perfect = abstention_accuracy([Answer("a", "corpus")], [False])
    assert perfect["precision"] == 1.0 and perfect["recall"] == 1.0
    with pytest.raises(ValueError):
        abstention_accuracy(answers, [True])


def test_quiz_quality():
    q = quiz_quality([[], ["answer not in source: 'AD 300'"], [], ["duplicate options"]])
    assert q["valid_rate"] == 0.5 and q["top_problems"][0][1] == 1


# --- datasets --------------------------------------------------------------

def test_load_eval_set(tmp_path):
    path = tmp_path / "set.jsonl"
    path.write_text("# comment\n" + "\n".join(json.dumps(i) for i in EVAL_SET) + "\n\n", encoding="utf-8")
    items = load_eval_set(path)
    assert len(items) == 6 and sum(should_abstain(i) for i in items) == 2
    assert describe(items)["type"]["date"] == 2


def test_load_eval_set_rejects_bad_rows(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"id": "q1", "question": "Who?"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing type"):
        load_eval_set(path)
    path.write_text('{"id": "q1", "question": "Who?", "type": "fact"}\n' * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_eval_set(path)


# --- judge -----------------------------------------------------------------

def test_parse_judgement_json_and_fences():
    j = parse_judgement('```json\n{"faithful": 5, "relevant": 4, "correct": 1, "rationale": "Wrong year."}\n```')
    assert (j.faithful, j.relevant, j.correct) == (1.0, 0.75, 0.0) and j.rationale == "Wrong year."
    j = parse_judgement('{"faithful": null, "relevant": "5", "correct": 9}')
    assert math.isnan(j.faithful) and j.relevant == 1.0 and j.correct == 1.0


def test_parse_judgement_text_fallback_and_failure():
    j = parse_judgement("Faithfulness: 4/5. Relevant - 5. Correct: 2")
    assert (j.faithful, j.relevant, j.correct) == (0.75, 1.0, 0.25)
    assert parse_judgement("I think it is a fine answer.") is None


def test_llm_judge_retries_then_falls_back(rome_chunks):
    answer = Answer("Constantinople was founded in AD 330 [1].", "corpus",
                    passages=[Passage(chunk=rome_chunks[2], score=1.0)])
    llm = FakeLLM(responses=["Looks good!", '{"faithful": 5, "relevant": 5, "correct": 5, "rationale": "ok"}'])
    j = LLMJudge(llm).judge("When was Constantinople founded?", answer, "AD 330")
    assert j.correct == 1.0 and len(llm.calls) == 2
    assert llm.calls[0][0]["content"] == JUDGE_PROMPT and "AD 330" in llm.calls[0][1]["content"]
    bad = LLMJudge(FakeLLM(responses=["no idea"]), max_retries=1).judge("q", answer)
    assert not bad.parsed and "unparseable" in bad.rationale


def test_judge_nulls_correct_without_reference():
    j = LLMJudge(FakeLLM(responses=['{"faithful": 5, "relevant": 5, "correct": 5}'])).judge(
        "Who was Augustus?", Answer("The first emperor.", "model"))
    assert math.isnan(j.correct) and math.isnan(j.faithful) and j.relevant == 1.0


def test_judge_sees_the_context_the_markers_refer_to(rome_chunks):
    context = "[1] (Gibbon) Constantine dedicated the city in AD 330.\n[2] (Gibbon) It stood on the Bosphorus."
    ans = Answer("It stood on the Bosphorus [2].", "corpus", meta={"context": context},
                 passages=[Passage(chunk=rome_chunks[0], score=1.0)])
    user = LLMJudge(FakeLLM()).build_messages("Where was Constantinople?", ans)[1]["content"]
    assert context in user and rome_chunks[0].text[:40] not in user


# --- runner ----------------------------------------------------------------

def make_ask(rome_chunks):
    """Scripted tutor: one right answer, one wrong citation, one false abstention, one true abstention,
    one out-of-scope question answered with a course badge, and one model-knowledge answer."""
    by_id = {c.id: c for c in rome_chunks}
    canned = {
        "q001": ("Constantine founded Constantinople in AD 330 [1].", "corpus", "gibbon-2-p88"),
        "q002": ("Odoacer deposed him in AD 476 [1].", "corpus", "wiki-hadrian-1"),
        "q003": (None, "corpus", None),
        "q004": (None, "corpus", None),
        "q005": ("Water on Mars boils at about 10 degrees because the air is thin.", "corpus", None),
        "q006": ("Augustus was the first Roman emperor.", "model", None),
    }
    questions = {i["question"]: i["id"] for i in EVAL_SET}

    def ask(question: str) -> Answer:
        text, source, cid = canned[questions[question]]
        if text is None:
            return Answer("NOT_IN_CORPUS", "corpus", abstained=True, latency_ms=5.0)
        if cid is None:
            return Answer(text, source, latency_ms=12.0)
        chunk = by_id[cid]
        return Answer(text, source, citations=[Citation(1, cid, chunk.source, chunk.page)],
                      passages=[Passage(chunk=chunk, score=1.0)], latency_ms=10.0)
    return ask


def test_run_suite_scores_and_groups(rome_chunks):
    report = run_suite(make_ask(rome_chunks), EVAL_SET)
    s = report.summary
    assert s["n"] == 6 and s["error_rate"] == 0.0
    assert s["abstention_precision"] == 0.5 and s["abstention_recall"] == 0.5
    assert s["false_abstention_rate"] == pytest.approx(1 / 3)
    assert s["citation_precision"] == 0.5 and s["retrieval_hit"] == 0.5
    assert s["corpus/n"] == 5 and s["model/n"] == 1 and s["corpus/abstained"] == 2
    assert s["model/token_recall"] == 1.0 and math.isnan(s["model/citation_precision"])
    q1 = next(r for r in report.rows if r["id"] == "q001")
    assert q1["token_recall"] == 1.0 and q1["citation_precision"] == 1.0
    md = report.to_markdown()
    assert md.startswith("# Evaluation report") and "## By answer source" in md and "| q003 |" in md


def test_out_of_scope_is_scored_normally_for_model_answers(rome_chunks):
    report = run_suite(lambda q: Answer("Nursultan Nazarbayev.", "model"), [
        {"id": "x1", "question": "Who was the first President of Kazakhstan?", "type": "out_of_scope",
         "answer": "Nursultan Nazarbayev", "sources": []}])
    assert report.rows[0]["token_recall"] == 1.0
    assert math.isnan(report.summary["abstention_recall"])


def test_run_suite_records_errors_and_uses_judge(rome_chunks):
    def ask(question):
        if "Hadrian" in question:
            raise TimeoutError("model server did not answer")
        return make_ask(rome_chunks)(question)
    judge = LLMJudge(FakeLLM(responses=['{"faithful": 4, "relevant": 5, "correct": 3, "rationale": "-"}']))
    report = run_suite(ask, EVAL_SET, judge=judge)
    assert report.summary["error_rate"] == pytest.approx(1 / 6)
    assert report.summary["judge_correct"] == 0.5
    assert "TimeoutError" in report.to_markdown()


def test_check_thresholds(rome_chunks):
    report = run_suite(make_ask(rome_chunks), EVAL_SET)
    failures = check_thresholds(report, DEFAULT_THRESHOLDS)
    assert failures == [
        "abstention_recall: 0.500 < min 0.800",
        "false_abstention_rate: 0.333 > max 0.150",
        "citation_precision: 0.500 < min 0.700",
    ]
    assert check_thresholds(report, {"token_recall": 0.5, "max:latency_ms_p95": 50}) == []
    assert check_thresholds(EvalReport(rows=[], summary={}), {"token_f1": 0.1}) == [
        "token_f1: missing (no rows produced this metric)"]


def test_thresholds_for_source():
    assert thresholds_for_source("corpus") == DEFAULT_THRESHOLDS
    assert "citation_precision" in thresholds_for_source("web")
    assert not any("abstention" in k for k in thresholds_for_source("web"))
    assert set(thresholds_for_source("model")) == {"token_recall", "max:error_rate"}
