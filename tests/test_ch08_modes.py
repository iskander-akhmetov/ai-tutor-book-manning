import pytest

from aitutor.llm import FakeLLM
from aitutor.tutor.modes import (
    CHECK_PROMPT,
    EXPLAIN_PROMPT,
    HINT_LADDER,
    LEVEL_GUIDE,
    NOT_IN_CORPUS,
    SOCRATIC_PROMPT,
    Mode,
    TeacherConfig,
    TutorState,
    advance,
    build_mode_messages,
    detect_intent,
    detect_intent_llm,
    next_mode,
    redirect_reply,
    tutor_turn,
)


def render(chunks):
    return "\n".join(
        f"[{i}] ({c.source}{', p. ' + str(c.page) if c.page else ''}) {c.text}" for i, c in enumerate(chunks, 1)
    )


@pytest.mark.parametrize(
    "message, intent",
    [
        ("Why did the Western Roman Empire fall?", "question"),
        ("Who was Odoacer", "question"),
        ("Tell me about Hadrian's Wall", "question"),
        ("Explain why Constantine moved the capital to Byzantium", "question"),
        ("Can I have a hint?", "ask_hint"),
        ("I'm stuck, give me a clue", "ask_hint"),
        ("Please explain", "ask_explain"),
        ("I give up, just tell me the answer", "ask_explain"),
        ("I think it was because of the Huns", "answer_attempt"),
        ("Was it Odoacer?", "answer_attempt"),
        ("Odoacer", "answer_attempt"),
        ("In AD 476", "answer_attempt"),
        ("Hi!", "chitchat"),
        ("Thanks a lot", "chitchat"),
        ("Thanks, but why did Augustus keep the Senate?", "question"),
        ("What will the weather be tomorrow?", "off_topic"),
        ("Tell me a joke", "off_topic"),
    ],
)
def test_detect_intent_english(message, intent):
    assert detect_intent(message) == intent


@pytest.mark.parametrize(
    "message",
    ["Дай подсказку", "Подскажи, пожалуйста", "Нужен намёк", "Кеңес беріңізші", "Маған кеңес керек"],
)
def test_detect_intent_hint_ru_kk(message):
    assert detect_intent(message) == "ask_hint"


def test_kazakh_soviet_union_is_not_a_hint_request():
    assert detect_intent("Кеңес Одағы қашан құрылды?") == "question"


def test_russian_and_kazakh_other_intents():
    assert detect_intent("Почему пал Рим?") == "question"
    assert detect_intent("Я думаю, из-за варваров") == "answer_attempt"
    assert detect_intent("Объясни") == "ask_explain"
    assert detect_intent("Рахмет") == "chitchat"
    assert detect_intent("Сәлеметсіз бе") == "chitchat"


def test_llm_classifier_used_only_when_rules_unsure():
    llm = FakeLLM(responses=['{"intent": "off_topic"}'])
    assert detect_intent_llm("Is the film Gladiator accurate?", llm) == "off_topic"
    assert detect_intent_llm("Give me a hint", llm) == "ask_hint"
    assert len(llm.calls) == 1


def test_llm_classifier_falls_back_on_garbage():
    llm = FakeLLM(responses=["I am not sure"])
    assert detect_intent_llm("Why did Rome fall?", llm) == "question"
    llm = FakeLLM(responses=['{"intent": "dance"}'])
    assert detect_intent_llm("Why did Rome fall?", llm) == "question"


def test_question_sets_topic_and_resets_hints():
    s = TutorState(hints_given=2, topic="old")
    s = advance(s, "question", "Why did the Western Empire fall?")
    assert s.mode is Mode.EXPLAIN
    assert s.topic == "Why did the Western Empire fall?"
    assert s.hints_given == 0
    assert s.turns == 1


def test_hint_ladder_escalates_to_full_explanation():
    s = advance(TutorState(), "question", "Who deposed Romulus Augustulus?")
    modes, hints = [], []
    for _ in range(4):
        s = advance(s, "ask_hint")
        modes.append(s.mode)
        hints.append(s.hints_given)
    assert modes == [Mode.HINT, Mode.HINT, Mode.HINT, Mode.EXPLAIN]
    assert hints == [1, 2, 3, 3]


def test_max_hints_is_configurable():
    s = TutorState(config=TeacherConfig(max_hints=1))
    s = advance(s, "ask_hint")
    assert s.mode is Mode.HINT
    assert advance(s, "ask_hint").mode is Mode.EXPLAIN


def test_answer_attempt_goes_to_check_but_socratic_continues():
    assert next_mode(TutorState(mode=Mode.HINT, hints_given=1), "answer_attempt") is Mode.CHECK
    assert next_mode(TutorState(mode=Mode.EXPLAIN), "answer_attempt") is Mode.CHECK
    assert next_mode(TutorState(mode=Mode.SOCRATIC), "answer_attempt") is Mode.SOCRATIC


def test_off_topic_and_chitchat_keep_mode():
    s = TutorState(mode=Mode.SOCRATIC, topic="fall of Rome")
    for intent in ("off_topic", "chitchat"):
        s2 = advance(s, intent, "hello")
        assert s2.mode is Mode.SOCRATIC
        assert s2.topic == "fall of Rome"
    assert "Roman Empire" in redirect_reply("off_topic", s)
    assert redirect_reply("question", s) is None


def test_teacher_allowed_modes_and_question_mode():
    cfg = TeacherConfig(allowed_modes=(Mode.HINT, Mode.SOCRATIC, Mode.CHECK), question_mode=Mode.SOCRATIC)
    s = advance(TutorState(config=cfg), "question", "Why did Rome fall?")
    assert s.mode is Mode.SOCRATIC
    assert advance(s, "ask_explain").mode is Mode.HINT
    no_hints = TeacherConfig(allowed_modes=(Mode.EXPLAIN, Mode.CHECK))
    assert next_mode(TutorState(config=no_hints), "ask_hint") is Mode.EXPLAIN


def test_question_mode_hint_counts_first_hint():
    s = advance(TutorState(config=TeacherConfig(question_mode=Mode.HINT)), "question", "Who founded Constantinople?")
    assert s.mode is Mode.HINT and s.hints_given == 1


def test_messages_contain_level_guide_context_and_mode(rome_chunks):
    ctx = render(rome_chunks[:2])
    s = TutorState(level="novice", topic="Augustus")
    msgs = build_mode_messages(Mode.EXPLAIN, "Who was Augustus?", ctx, s, [])
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert LEVEL_GUIDE["novice"] in msgs[0]["content"]
    assert EXPLAIN_PROMPT in msgs[0]["content"]
    assert NOT_IN_CORPUS in msgs[0]["content"]
    assert "[1] (Augustus, p. 12)" in msgs[-1]["content"]
    assert "Who was Augustus?" in msgs[-1]["content"]
    assert "mode = explain" in msgs[-1]["content"]


@pytest.mark.parametrize("mode, prompt", [(Mode.SOCRATIC, SOCRATIC_PROMPT), (Mode.CHECK, CHECK_PROMPT)])
def test_each_mode_prompt_is_used(mode, prompt):
    msgs = build_mode_messages(mode, "q", "[1] x", TutorState(), [])
    assert prompt in msgs[0]["content"]


def test_hint_messages_follow_ladder():
    for n in (1, 2, 3, 5):
        msgs = build_mode_messages(Mode.HINT, "hint please", "[1] x", TutorState(hints_given=n), [])
        assert HINT_LADDER[min(n, 3)] in msgs[0]["content"]


def test_history_is_trimmed_and_old_system_messages_dropped():
    history = [{"role": "system", "content": "old system"}]
    history += [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)]
    msgs = build_mode_messages(Mode.EXPLAIN, "q", "[1] x", TutorState(), history, max_history=4)
    assert len(msgs) == 6
    assert sum(m["role"] == "system" for m in msgs) == 1
    assert msgs[1]["content"] == "m16"


def test_unknown_level_falls_back_to_intermediate():
    msgs = build_mode_messages(Mode.EXPLAIN, "q", "", TutorState(level="phd"), [])
    assert LEVEL_GUIDE["intermediate"] in msgs[0]["content"]
    assert "(no passages found)" in msgs[-1]["content"]


def replay(state, messages):
    trace = []
    for msg in messages:
        intent = detect_intent(msg)
        state = advance(state, intent, msg)
        trace.append((intent, state.mode, state.hints_given))
    return state, trace


def test_transcript_novice_homework_preset():
    homework = TeacherConfig(question_mode=Mode.HINT, max_hints=2)
    state, trace = replay(
        TutorState(level="novice", config=homework),
        [
            "Why did the Western Roman Empire fall?",
            "the barbarians?",
            "I don't know, give me a hint",
            "Just tell me the answer",
        ],
    )
    assert trace == [
        ("question", Mode.HINT, 1),
        ("answer_attempt", Mode.CHECK, 1),
        ("ask_hint", Mode.HINT, 2),
        ("ask_explain", Mode.EXPLAIN, 2),
    ]
    assert state.topic == "Why did the Western Roman Empire fall?"


def test_transcript_socratic_seminar_preset():
    seminar = TeacherConfig(allowed_modes=(Mode.HINT, Mode.SOCRATIC, Mode.CHECK), question_mode=Mode.SOCRATIC)
    state, trace = replay(
        TutorState(config=seminar),
        [
            "Was 476 really the end of the Roman Empire?",
            "That there was an Eastern part too",
            "It probably continued",
            "The western half of the empire ended in 476 but the eastern half went on with Constantinople as its capital",
        ],
    )
    assert [t[0] for t in trace] == ["question"] + ["answer_attempt"] * 3
    assert all(t[1] is Mode.SOCRATIC for t in trace)
    assert state.topic == "Was 476 really the end of the Roman Empire?"


def test_tutor_turn_retrieves_for_topic_on_hint(rome_chunks):
    seen = []

    def retrieve(q):
        seen.append(q)
        return render(rome_chunks[3:4])

    llm = FakeLLM(responder=lambda msgs: msgs[0]["content"].split("# Current mode: ")[1].split("\n")[0])
    s, history = TutorState(), []
    reply, s = tutor_turn(llm, "Who deposed Romulus Augustulus?", s, history, retrieve)
    assert reply == "explain"
    reply, s = tutor_turn(llm, "Can I get a hint?", s, history, retrieve)
    assert reply == "hint"
    assert seen == ["Who deposed Romulus Augustulus?"] * 2
    reply, s = tutor_turn(llm, "What's the weather like?", s, history, retrieve)
    assert "outside" in reply and len(llm.calls) == 2
