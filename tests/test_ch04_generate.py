from dataclasses import dataclass

import pytest

from aitutor.config import Settings
from aitutor.generate import (
    ABSTAIN_MESSAGE, GROUNDED_PROMPT, MODEL_WARNING, NOT_IN_CORPUS, NOT_IN_RESULTS,
    GroundedGenerator, citation_markers, parse_citations, parse_structured, split_answer,
    unsupported_sentences,
)
from aitutor.llm import FakeLLM
from aitutor.web_search import FakeWebSearch, WebResult, filter_allowed

try:
    from aitutor.compress import CompressedContext
except ImportError:
    @dataclass
    class CompressedContext:
        sentences: list

        def render(self, chunks_by_id):
            lines = []
            for i, (sent, cid) in enumerate(self.sentences, 1):
                c = chunks_by_id[cid]
                where = f"{c.source}, p. {c.page}" if c.page else c.source
                lines.append(f"[{i}] ({where}) {sent}")
            return "\n".join(lines)


def settings(model=True, web=True, domains=None):
    return Settings(allow_model_fallback=model, allow_web_fallback=web, web_allow_domains=domains or [])


@pytest.fixture
def chunks_by_id(rome_chunks):
    return {c.id: c for c in rome_chunks}


@pytest.fixture
def context():
    return CompressedContext(sentences=[
        ("Augustus, the first emperor, governed Rome from 27 BC until his death in AD 14.", "gibbon-1-p12"),
        ("He kept the forms of the Republic while holding supreme power.", "gibbon-1-p12"),
        ("Constantine founded Constantinople in AD 330 on the site of Byzantium.", "gibbon-2-p88"),
    ])


WEB = [
    WebResult("Battle of Adrianople", "https://en.wikipedia.org/wiki/Battle_of_Adrianople",
              "The Battle of Adrianople was fought in 378 between the Roman army led by Valens and Gothic rebels."),
    WebResult("Some blog", "https://history-blog.example.com/adrianople", "Valens died at Adrianople."),
]


def test_citation_markers_both_styles():
    assert citation_markers("A [2]. B [1, 3]. C [3][4].") == [2, 1, 3, 4]


def test_parse_citations_maps_to_chunks(context, chunks_by_id):
    text = "Augustus ruled from 27 BC to AD 14 [1]. He kept republican forms [2]. Wrong [9]."
    cites = parse_citations(text, context, chunks_by_id)
    assert [c.marker for c in cites] == [1, 2]
    assert cites[0].chunk_id == "gibbon-1-p12" and cites[0].page == 12 and cites[0].source == "Augustus"
    assert cites[0].quote.startswith("Augustus, the first emperor")


def test_unsupported_sentences():
    text = ("Augustus was the first emperor [1]. He was very popular with everyone. "
            "The course materials do not cover his childhood.")
    assert unsupported_sentences(text) == ["He was very popular with everyone."]
    assert len(split_answer("- First point here [1].\n- Second point here [2].")) == 2


def test_grounded_answer_with_citations(context, chunks_by_id):
    llm = FakeLLM(["Augustus governed Rome from 27 BC until AD 14 [1]. He kept the forms of the Republic [2]."])
    ans = GroundedGenerator(llm, settings=settings()).answer("Who was Augustus?", context, chunks_by_id, level="novice")
    assert ans.source == "corpus" and ans.badge == "Course materials" and not ans.abstained
    assert [c.chunk_id for c in ans.citations] == ["gibbon-1-p12", "gibbon-1-p12"]
    assert ans.meta["unsupported"] == [] and ans.meta["supported_ratio"] == 1.0
    system = llm.calls[0][0]["content"]
    assert "[1] (Augustus, p. 12)" in system and NOT_IN_CORPUS in system and "beginner" in system


def test_abstains_on_token(context, chunks_by_id):
    ans = GroundedGenerator(FakeLLM([NOT_IN_CORPUS]), settings=settings()).answer(
        "When was the Battle of Adrianople?", context, chunks_by_id)
    assert ans.abstained and ans.source == "corpus" and ans.text == ABSTAIN_MESSAGE
    assert ans.meta["reason"] == "model_abstained" and ans.meta["fallbacks"] == ["model", "web"]


def test_abstains_on_paraphrased_refusal(context, chunks_by_id):
    llm = FakeLLM(["The course materials do not cover who built the Eiffel Tower [1][4]."])
    ans = GroundedGenerator(llm, settings=settings()).answer("Who built the Eiffel Tower?", context, chunks_by_id)
    assert ans.abstained and ans.meta["reason"] == "model_abstained" and ans.citations == []


@pytest.mark.parametrize("refusal", [
    "К сожалению, в предоставленных материалах нет информации о том, как приготовить бешбармак [1][4].",
    "В материалах курса нет ответа на этот вопрос [2].",
    "Курс материалдарында бұл туралы ақпарат жоқ [1].",
])
def test_abstains_on_paraphrased_refusal_in_russian_and_kazakh(refusal, context, chunks_by_id):
    ans = GroundedGenerator(FakeLLM([refusal]), settings=settings()).answer("?", context, chunks_by_id)
    assert ans.abstained and ans.meta["reason"] == "model_abstained"


@pytest.mark.parametrize("question, expected", [
    ("Как приготовить бешбармак?", "В материалах курса нет ответа на этот вопрос."),
    ("Бешбармақты қалай дайындайды?", "Курс материалдарында бұл сұраққа жауап жоқ."),
    ("How do I cook beshbarmak?", ABSTAIN_MESSAGE),
])
def test_abstention_message_follows_the_question_language(question, expected, context, chunks_by_id):
    ans = GroundedGenerator(FakeLLM([NOT_IN_CORPUS]), settings=settings()).answer(question, context, chunks_by_id)
    assert ans.abstained and ans.text == expected


def test_one_word_answer_with_citation_is_kept(context, chunks_by_id):
    ans = GroundedGenerator(FakeLLM(["Valens [1]."]), settings=settings()).answer("Who?", context, chunks_by_id)
    assert not ans.abstained and [c.marker for c in ans.citations] == [1]


def test_one_word_answer_without_citation_abstains(context, chunks_by_id):
    ans = GroundedGenerator(FakeLLM(["Valens."]), settings=settings()).answer("Who?", context, chunks_by_id)
    assert ans.abstained and ans.meta["reason"] == "low_support"


def test_partial_russian_answer_with_non_coverage_sentence_is_kept(context, chunks_by_id):
    llm = FakeLLM(["Касым-хан был сыном Джанибек-хана [3]. В материалах курса нет других сведений о его семье."])
    ans = GroundedGenerator(llm, settings=settings()).answer("Чей сын Касым-хан?", context, chunks_by_id)
    assert not ans.abstained


def test_partial_answer_with_non_coverage_sentence_is_kept(context, chunks_by_id):
    llm = FakeLLM(["Constantine founded Constantinople in AD 330 [3]. The course materials do not cover its population."])
    ans = GroundedGenerator(llm, settings=settings()).answer("Who founded Constantinople?", context, chunks_by_id)
    assert not ans.abstained


def test_abstains_on_empty_context_without_calling_llm(chunks_by_id):
    llm = FakeLLM(["should not be used"])
    ans = GroundedGenerator(llm, settings=settings(web=False)).answer("Anything?", CompressedContext(sentences=[]), chunks_by_id)
    assert ans.abstained and ans.meta["reason"] == "empty_context" and ans.meta["fallbacks"] == ["model"]
    assert llm.calls == []


def test_abstains_when_answer_is_mostly_uncited(context, chunks_by_id):
    llm = FakeLLM(["Augustus was a great man. He loved poetry and Greek art. He ruled until AD 14 [1]."])
    ans = GroundedGenerator(llm, settings=settings()).answer("Who was Augustus?", context, chunks_by_id)
    assert ans.abstained and ans.meta["reason"] == "low_support" and len(ans.meta["unsupported"]) == 2


def test_structured_output(context, chunks_by_id):
    raw = '{"abstain": false, "sentences": [{"text": "Constantine founded Constantinople in AD 330.", "citations": [3]}]}'
    assert parse_structured(raw) == "Constantine founded Constantinople in AD 330. [3]"
    assert parse_structured('{"abstain": true, "sentences": []}') == NOT_IN_CORPUS
    ans = GroundedGenerator(FakeLLM([raw]), settings=settings(), structured=True).answer(
        "Who founded Constantinople?", context, chunks_by_id)
    assert ans.citations[0].chunk_id == "gibbon-2-p88"


def test_model_fallback_sets_source_badge_and_warning():
    llm = FakeLLM(["The Battle of Adrianople took place in AD 378 [1]. See https://example.com/x"])
    ans = GroundedGenerator(llm, settings=settings()).answer_from_model("When was Adrianople?")
    assert ans.source == "model" and ans.badge == "Model knowledge (not verified)"
    assert ans.meta["warning"] == MODEL_WARNING
    assert "[1]" not in ans.text and "http" not in ans.text and ans.citations == []


def test_web_fallback_cites_only_retrieved_urls():
    llm = FakeLLM(["Valens was killed at Adrianople in 378 [1]. More at https://evil.example.org/page [2]."])
    ans = GroundedGenerator(llm, settings=settings()).answer_from_web("Adrianople", FakeWebSearch(WEB))
    assert ans.source == "web" and ans.badge == "Web" and not ans.abstained
    assert [c.url for c in ans.citations] == [WEB[0].url, WEB[1].url]
    assert "evil.example.org" not in ans.text


def test_web_allow_list_from_settings():
    llm = FakeLLM(["Valens died in 378 [1]."])
    web = FakeWebSearch(WEB)
    ans = GroundedGenerator(llm, settings=settings(domains=["wikipedia.org"])).answer_from_web("Adrianople", web)
    assert ans.meta["results"] == [WEB[0].url]
    assert "history-blog" not in llm.calls[0][0]["content"]
    assert filter_allowed(WEB, []) == WEB


def test_web_no_results_and_model_abstention():
    gen = GroundedGenerator(FakeLLM([NOT_IN_RESULTS]), settings=settings())
    empty = gen.answer_from_web("x", FakeWebSearch(WEB), allow_domains=["britannica.com"])
    assert empty.abstained and empty.meta["reason"] == "no_results"
    ans = gen.answer_from_web("x", FakeWebSearch(WEB))
    assert ans.abstained and ans.meta["reason"] == "model_abstained"


def test_disabled_fallbacks_raise():
    gen = GroundedGenerator(FakeLLM(["x"]), settings=settings(model=False, web=False))
    with pytest.raises(PermissionError, match="allow_model_fallback"):
        gen.answer_from_model("q")
    with pytest.raises(PermissionError, match="allow_web_fallback"):
        gen.answer_from_web("q", FakeWebSearch(WEB))
    assert gen.fallbacks() == []


def test_prompt_is_module_constant():
    assert "{context}" in GROUNDED_PROMPT and "{abstain}" in GROUNDED_PROMPT
