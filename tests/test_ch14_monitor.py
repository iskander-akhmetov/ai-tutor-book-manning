import json
import re
from datetime import datetime, timedelta, timezone

import pytest

from aitutor.monitor.events import EventLogger, corpus_fingerprint, read_events
from aitutor.monitor.report import drift, js_divergence, volume_by_day, weekly_report
from aitutor.monitor.triage import (cluster_questions, failure_cases, implicit_signals, prioritize,
                                    to_eval_cases)
from aitutor.types import Answer, Citation

EVAL_KEYS = {"id", "question", "answer", "sources", "type", "level"}
EVAL_TYPES = {"fact", "date", "who", "compare", "why", "out_of_scope"}
EVAL_LEVELS = {"novice", "intermediate", "expert"}


def fake_redact(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", text)
    return re.sub(r"\b\d{12}\b", "[IIN]", text)


class Clock:
    def __init__(self, start: datetime):
        self.t = start

    def __call__(self) -> datetime:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += timedelta(seconds=seconds)


def ev(aid, q, source="corpus", abstained=False, latency=1000.0, session="s1", ts="2026-10-05T10:00:00+00:00"):
    return {"v": 1, "type": "answer", "ts": ts, "answer_id": aid, "session": session, "question": q,
            "answer": "...", "source": source, "abstained": abstained, "citations": [], "latency_ms": latency,
            "model": "fake", "corpus_version": "c1", "level": "intermediate"}


def fb(aid, rating, comment=None):
    return {"v": 1, "type": "feedback", "ts": "2026-10-05T12:00:00+00:00", "answer_id": aid,
            "rating": rating, "comment": comment}


@pytest.fixture
def week():
    return [
        ev("a1", "When did Augustus become emperor?", latency=800, session="s1", ts="2026-10-05T10:00:00+00:00"),
        ev("a1b", "When did Augustus become the emperor of Rome?", latency=700, session="s1",
           ts="2026-10-05T10:00:40+00:00"),
        ev("a2", "Who founded Constantinople?", latency=900, session="s2", ts="2026-10-05T11:00:00+00:00"),
        ev("a3", "What did the Huns eat?", abstained=True, latency=600, session="s3", ts="2026-10-06T09:00:00+00:00"),
        ev("a4", "What did the Huns eat?", source="web", latency=3000, session="s3", ts="2026-10-06T09:01:00+00:00"),
        ev("a5", "Why did the Western Empire fall?", latency=1200, session="s4", ts="2026-10-07T09:00:00+00:00"),
        fb("a2", 1), fb("a5", -1, "too vague"),
    ]


def test_logger_writes_redacted_jsonl(tmp_path):
    clock = Clock(datetime(2026, 10, 5, 10, 0, tzinfo=timezone.utc))
    log = EventLogger(tmp_path / "logs" / "events.jsonl", redact=fake_redact, corpus_version="abc123", clock=clock)
    ans = Answer(text="Augustus ruled from 27 BC [1].", source="corpus",
                 citations=[Citation(marker=1, chunk_id="gibbon-1-p12", source="Augustus", page=12)],
                 usage={"prompt_tokens": 120, "completion_tokens": 9}, meta={"model": "fake"})
    log.log_answer(answer_id="a1", question="I am aida@example.com, IIN 990101300123. Who was Augustus?",
                   answer=ans, session_id="raw-session-token", latency_ms=812.34)
    log.log_feedback(answer_id="a1", rating=-1, comment="mail me at aida@example.com")
    log.log_signal(kind="press_web_fallback", answer_id="a1", session_id="raw-session-token")
    raw = (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8")
    assert "aida@example.com" not in raw and "990101300123" not in raw and "raw-session-token" not in raw
    lines = [json.loads(x) for x in raw.splitlines()]
    assert [e["type"] for e in lines] == ["answer", "feedback", "signal"]
    a = lines[0]
    assert a["question"].startswith("I am [EMAIL], IIN [IIN].")
    assert a["citations"] == ["gibbon-1-p12"] and a["corpus_version"] == "abc123"
    assert a["latency_ms"] == 812.3 and a["ts"] == "2026-10-05T10:00:00+00:00"
    assert a["session"] == lines[2]["session"] and len(a["session"]) == 16
    assert read_events(tmp_path / "logs" / "events.jsonl") == lines


def test_unknown_signal_rejected(tmp_path):
    log = EventLogger(tmp_path / "e.jsonl", redact=str)
    with pytest.raises(ValueError):
        log.log_signal(kind="liked_it")


def test_read_events_skips_torn_lines(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_text('{"type": "answer", "answer_id": "a"}\n{"type": "ans', encoding="utf-8")
    assert read_events(p) == [{"type": "answer", "answer_id": "a"}]
    assert read_events(tmp_path / "missing.jsonl") == []


def test_weekly_report_numbers(week):
    r = weekly_report(week)
    assert r["volume"] == 6 and r["sessions"] == 4
    assert r["abstention_rate"] == 0.2
    assert r["by_source"] == {"corpus": 5, "model": 0, "web": 1}
    assert r["fallback_share"]["web"] == 0.1667
    assert r["fallback_after_abstention"] == 1.0
    assert r["latency_p50_ms"] == 850.0
    assert r["latency_p95_ms"] == pytest.approx(2550.0)
    assert r["feedback_rate"] == 0.3333 and r["thumbs_down_rate"] == 0.5
    assert r["top_unanswered_topics"][0] == ("huns", 2)
    assert r["rephrase_rate"] == 0.1667
    assert volume_by_day(week) == {"2026-10-05": 3, "2026-10-06": 2, "2026-10-07": 1}


def test_js_divergence_bounds():
    assert js_divergence([1, 0], [1, 0]) == 0.0
    assert js_divergence([1, 0], [0, 1]) == 1.0


def _questions(templates, names, n):
    return [templates[i % len(templates)].format(names[i % len(names)]) for i in range(n)]


def test_drift_detects_shift():
    tpl = ["When did {} rule?", "Who succeeded {}?", "What wars did {} fight?"]
    west = _questions(tpl, ["Augustus", "Trajan", "Hadrian", "Nero"], 40)
    east = _questions(tpl, ["Justinian", "Heraclius", "Basil"], 40)
    prev = [ev(f"p{i}", q) for i, q in enumerate(west)]
    same = [ev(f"s{i}", q) for i, q in enumerate(west)]
    curr = [ev(f"c{i}", q) for i, q in enumerate(west[:10] + east[:30])]
    stable, shifted = drift(prev, same), drift(prev, curr)
    assert stable["js_topics"] < 0.05 and not stable["alert"]
    assert shifted["js_topics"] > stable["js_topics"] + 0.2 and shifted["alert"]
    assert "justinian" in dict(shifted["new_terms"])


def test_failure_cases_selection(week):
    fails = {f["answer_id"]: f for f in failure_cases(week)}
    assert set(fails) == {"a1", "a3", "a4", "a5"}
    assert fails["a1"]["reasons"] == ["rephrased"]
    assert fails["a3"]["reasons"] == ["abstained"]
    assert fails["a4"]["reasons"] == ["fallback_web"]
    assert fails["a5"]["reasons"] == ["thumbs_down"] and fails["a5"]["comment"] == "too vague"
    assert failure_cases(week)[0]["answer_id"] == "a5"


def test_implicit_signals(week):
    sig = implicit_signals(week)
    assert sig["rephrased"] == ["a1"]
    assert sig["abandoned_after_abstention"] == []
    assert implicit_signals(week[:4])["abandoned_after_abstention"] == ["a3"]


def test_cluster_questions_returns_n_clusters():
    qs = ["When was Hadrian's Wall built?", "Who built Hadrian's Wall?", "How long is Hadrian's Wall?",
          "Why did Rome fall in 476?", "What caused the fall of Rome?", "Did Rome fall when Odoacer took power in 476?",
          "What did gladiators eat?", "Were gladiators slaves?", "How did gladiators train?"]
    clusters = cluster_questions(qs, n_clusters=3)
    assert len(clusters) == 3 and sum(c["size"] for c in clusters) == len(qs)
    groups = [set(c["questions"]) for c in clusters]
    assert set(qs[6:]) in groups
    assert all(c["example"] in c["questions"] and c["terms"] for c in clusters)
    assert len(cluster_questions(qs[:2], n_clusters=8)) == 2


def test_prioritize_orders_by_frequency_times_impact(week):
    rows = prioritize(failure_cases(week), n_clusters=2)
    assert rows[0]["priority"] >= rows[-1]["priority"]
    assert all(r["priority"] == pytest.approx(r["frequency"] * r["impact"], abs=0.01) for r in rows)


def test_to_eval_cases_schema(week):
    rows = to_eval_cases(failure_cases(week))
    assert len(rows) == 3
    for r in rows:
        assert EVAL_KEYS <= set(r) and set(r) - EVAL_KEYS <= {"meta"}
        assert r["id"].startswith("mon-") and r["answer"] == "" and r["sources"] == []
        assert r["type"] in EVAL_TYPES and r["level"] in EVAL_LEVELS
        assert r["meta"]["needs_review"] is True
        json.dumps(r)
    assert {r["type"] for r in rows} == {"fact", "why", "date"}


def test_corpus_fingerprint_changes_with_text(rome_chunks):
    v1 = corpus_fingerprint(rome_chunks)
    assert v1 == corpus_fingerprint(list(reversed(rome_chunks)))
    rome_chunks[0].text += " Edited."
    assert corpus_fingerprint(rome_chunks) != v1
