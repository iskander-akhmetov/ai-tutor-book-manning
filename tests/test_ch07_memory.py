import json
from datetime import datetime, timedelta, timezone

import pytest

from aitutor.llm import FakeLLM
from aitutor.tutor.memory import (
    SUMMARY_PROMPT,
    Card,
    ConversationMemory,
    LearnerStore,
    ewma_mastery,
    quality_from_score,
    sm2_update,
)
from aitutor.tutor.tools import (
    STEP_LIMIT_FALLBACK,
    TOOL_PROMPT,
    Tool,
    ToolCallError,
    default_tools,
    parse_tool_call,
    run_tool_loop,
)
from aitutor.types import Passage

T0 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)


class StubRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.queries = []

    def search(self, query, k=10):
        self.queries.append(query)
        words = set(query.lower().split())
        scored = sorted(self.chunks, key=lambda c: -len(words & set(c.text.lower().split())))
        return [Passage(chunk=c, score=1.0, rank=i + 1, retriever="stub") for i, c in enumerate(scored[:k])]


def test_sm2_intervals_for_known_sequence():
    card = Card("ana", "q-odoacer", due=T0)
    seen = []
    now = T0
    for q in [5, 5, 4, 3, 2, 4, 4, 5]:
        card = sm2_update(card, q, now=now)
        seen.append((card.repetitions, card.interval_days, card.easiness))
        now = card.due
    assert [s[1] for s in seen] == [1, 6, 17, 44, 1, 1, 6, 16]
    assert [s[0] for s in seen] == [1, 2, 3, 4, 0, 1, 2, 3]
    assert seen[3][2] == pytest.approx(2.56)
    assert seen[4][2] == pytest.approx(2.56)
    assert card.due == now


def test_sm2_easiness_floor_and_validation():
    card = Card("ana", "x", easiness=1.35, interval_days=6, repetitions=2, due=T0)
    assert sm2_update(card, 3, now=T0).easiness == pytest.approx(1.3)
    with pytest.raises(ValueError):
        sm2_update(card, 6)


def test_quality_and_ewma():
    assert [quality_from_score(s) for s in (0.0, 0.49, 0.5, 1.0, 1.7)] == [0, 2, 2, 5, 5]
    assert ewma_mastery([1, 1, 1]) == pytest.approx(0.657)
    assert ewma_mastery([]) == 0.0


def test_store_crud_profile_and_mastery():
    store = LearnerStore()
    store.upsert_learner("ana", level="novice", lang="ru")
    store.record_interaction("ana", "Constantine", "When was Constantinople founded?", "corpus")
    store.record_interaction("ana", "Fall of the West", "Who deposed Romulus Augustulus?", "corpus")
    store.record_quiz("ana", "q1", "Constantine", 1.0, now=T0)
    store.record_quiz("ana", "q2", "Constantine", 0.5, now=T0 + timedelta(minutes=1))
    store.record_quiz("ana", "q3", "Fall of the West", 0.0, now=T0 + timedelta(minutes=2))
    p = store.get_profile("ana")
    assert p["level"] == "novice" and p["lang"] == "ru"
    assert p["topics_covered"] == ["Constantine", "Fall of the West"]
    assert p["quizzes_taken"] == 3
    m = store.mastery("ana")
    assert m["Constantine"] == pytest.approx(0.3 * 0.5 + 0.7 * 0.3)
    assert m["Fall of the West"] == 0.0
    store.upsert_learner("ana", level="expert")
    assert store.get_profile("ana")["level"] == "expert"
    assert store.get_profile("nobody") == {}


def test_due_reviews_from_quiz_results():
    store = LearnerStore()
    store.record_quiz("ana", "q-ok", "Augustus", 1.0, now=T0)
    store.record_quiz("ana", "q-bad", "Hadrian", 0.2, now=T0)
    store.save_card(Card("ana", "q-later", interval_days=30, repetitions=3, due=T0 + timedelta(days=30)))
    assert store.due_reviews("ana", now=T0) == []
    due = store.due_reviews("ana", now=T0 + timedelta(days=1))
    assert {c.item_id for c in due} == {"q-ok", "q-bad"}
    assert store.get_card("ana", "q-bad").repetitions == 0
    assert len(store.due_reviews("ana", now=T0 + timedelta(days=31))) == 3


def test_forget_learner_removes_everything(tmp_path):
    store = LearnerStore(tmp_path / "learners.db")
    for who in ("ana", "ben"):
        store.upsert_learner(who)
        store.record_interaction(who, "Augustus", "Who was the first emperor?", "corpus")
        store.record_quiz(who, "q1", "Augustus", 0.8, now=T0)
    store.forget_learner("ana")
    for table in ("learners", "interactions", "quiz_results", "cards"):
        n = store.conn.execute(f"SELECT COUNT(*) FROM {table} WHERE learner_id = 'ana'").fetchone()[0]
        assert n == 0, table
    assert store.get_profile("ana") == {}
    assert store.get_profile("ben")["quizzes_taken"] == 1
    store.close()


def test_minimisation_and_retention():
    store = LearnerStore(keep_question_text=False, retention_days=30)
    store.record_interaction("ana", "Augustus", "My name is Ana, call me at +7 701 000 0000", "corpus")
    assert store.conn.execute("SELECT question FROM interactions").fetchone()[0] is None
    assert store.purge_expired(now=datetime.now(timezone.utc) + timedelta(days=31)) == 1


def test_conversation_memory_window_without_llm():
    mem = ConversationMemory(max_turns=4)
    for i in range(6):
        mem.add("user", f"q{i}")
    assert [m["content"] for m in mem.messages()] == ["q3", "q4", "q5"]
    assert mem.summary == ""


def test_conversation_memory_summarises_older_turns():
    llm = FakeLLM(responses=["Learner asked about Constantine and the founding of Constantinople in AD 330."])
    mem = ConversationMemory(max_turns=4, llm=llm)
    turns = [("user", "Who founded Constantinople?"), ("assistant", "Constantine, in AD 330 [1]."),
             ("user", "Where was it built?"), ("assistant", "On the site of Byzantium [1]."),
             ("user", "Why move the capital?")]
    for role, text in turns:
        mem.add(role, text)
    msgs = mem.messages()
    assert msgs[0]["role"] == "system" and "AD 330" in msgs[0]["content"]
    assert msgs[-1]["content"] == "Why move the capital?"
    assert len(msgs) <= 1 + 4
    assert len(llm.calls) == 1
    prompt = llm.calls[0][0]["content"]
    assert "Who founded Constantinople?" in prompt and "Why move the capital?" not in prompt
    assert "{transcript}" in SUMMARY_PROMPT


def test_tool_loop_executes_tool_then_answers(rome_chunks):
    store = LearnerStore()
    store.upsert_learner("ana")
    retriever = StubRetriever(rome_chunks)
    llm = FakeLLM(responses=[
        '{"tool": "search_course", "arguments": {"query": "Odoacer deposed Romulus Augustulus", "k": "2"}}',
        "In AD 476 Odoacer deposed Romulus Augustulus [wiki-fall-1].",
    ])
    text, trace = run_tool_loop(llm, default_tools(store, retriever, "ana"),
                                [{"role": "user", "content": "Who ended the Western Roman Empire?"}])
    assert text.startswith("In AD 476")
    assert trace[0]["tool"] == "search_course" and trace[0]["arguments"]["k"] == 2
    assert trace[0]["result"][0]["chunk_id"] == "wiki-fall-1"
    assert "TOOL_RESULT search_course" in llm.calls[1][-1]["content"]
    assert "search_course" in llm.calls[0][0]["content"]


def test_schedule_review_and_profile_tools(rome_chunks):
    store = LearnerStore()
    tools = {t.name: t for t in default_tools(store, StubRetriever(rome_chunks), "ana")}
    out = tools["schedule_review"].func(item_id="topic:Hadrian", quality=2)
    assert out["interval_days"] == 1
    assert store.get_card("ana", "topic:Hadrian") is not None
    assert tools["get_profile"].func()["learner_id"] == "ana"


def test_step_limit_respected():
    call = '{"tool": "get_profile", "arguments": {}}'
    llm = FakeLLM(responses=[call])
    store = LearnerStore()
    store.upsert_learner("ana")
    text, trace = run_tool_loop(llm, default_tools(store, StubRetriever([]), "ana"),
                                [{"role": "user", "content": "What should I review?"}], max_steps=3)
    assert len(llm.calls) == 4
    assert sum(1 for t in trace if t.get("tool") == "get_profile") == 3
    assert trace[-1]["stopped"] == "max_steps"
    assert text == STEP_LIMIT_FALLBACK


def test_malformed_json_and_unknown_tool_are_reported_back():
    llm = FakeLLM(responses=[
        '{"tool": "search_course", "arguments": {"query": "Hadrian"',
        '{"tool": "delete_database", "arguments": {}}',
        '{"tool": "echo", "arguments": {"text": 5}}',
        "Hadrian's Wall was begun in AD 122.",
    ])
    echo = Tool("echo", "Echo text.", {"type": "object", "properties": {"text": {"type": "string"}},
                                       "required": ["text"]}, lambda text: text)
    text, trace = run_tool_loop(llm, [echo], [{"role": "user", "content": "When was Hadrian's Wall begun?"}])
    assert text == "Hadrian's Wall was begun in AD 122."
    assert "malformed JSON" in trace[0]["error"]
    assert "unknown tool" in trace[1]["error"]
    assert "must be string" in trace[2]["error"]
    assert llm.calls[1][-1]["content"].startswith("TOOL_ERROR")


def test_parse_tool_call_variants():
    assert parse_tool_call("Augustus ruled from 27 BC to AD 14.") is None
    fenced = '```json\n{"tool": "get_profile", "arguments": {}}\n```'
    assert parse_tool_call(fenced) == {"tool": "get_profile", "arguments": {}}
    with pytest.raises(ToolCallError):
        parse_tool_call('{"tool": "x", "arguments": [1, 2]}')
    assert "{tools}" in TOOL_PROMPT
    json.loads('{"tool": "search_course", "arguments": {"query": "who deposed Romulus Augustulus"}}')
