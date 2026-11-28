import json
import sys
from pathlib import Path

import pytest

from aitutor.multilingual.answer_lang import (
    ABSTAIN_MESSAGE,
    LANGUAGE_INSTRUCTION,
    answer_language,
    with_language,
)
from aitutor.multilingual.cost import PARALLEL_SAMPLE, count_words, sample_texts, token_ratio
from aitutor.multilingual.lang import detect_language, script_profile
from aitutor.multilingual.stem import kazakh_stem, stem, tokenize_ml

EVAL = Path(__file__).resolve().parents[1] / "eval_sets" / "kz_trilingual.jsonl"


@pytest.mark.parametrize("text,lang", [
    ("Who founded the Kazakh Khanate?", "en"),
    ("Kerei and Janibek", "en"),
    ("Кто основал Казахское ханство?", "ru"),
    ("Когда жил Абылай-хан?", "ru"),
    ("Қазақ хандығын кім құрды?", "kk"),
    ("Абылай хан кім?", "kk"),
    ("Керей мен Жанибек", "kk"),
    ("1465", "other"),
    ("Хто заснував Казахське ханство? Їх було двоє.", "other"),
])
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def test_script_profile_counts_kazakh_letters():
    p = script_profile("Жәнібек хан")
    assert p["cyrillic"] == 10 and p["kazakh"] == 2 and p["latin"] == 0


@pytest.mark.parametrize("word,expected", [
    ("хандар", "хан"),
    ("ханның", "хан"),
    ("хандары", "хан"),
    ("хандығы", "хандық"),
    ("хандығының", "хандық"),
    ("хандықтың", "хандық"),
    ("жүздері", "жүз"),
    ("жоңғарлармен", "жоңғар"),
    ("Ресейге", "ресей"),
    ("Абылайдың", "абылай"),
    ("қаласын", "қала"),
    ("Қасымның", "қасым"),
    ("Қасым", "қасым"),
    ("Орда", "орда"),
])
def test_kazakh_stem(word, expected):
    assert kazakh_stem(word) == expected


def test_kazakh_stem_known_limit_vowel_elision():
    assert kazakh_stem("халқының") == "халқ"


def test_russian_and_english_stemming():
    assert stem("ханства", "ru") == stem("ханство", "ru") == "ханств"
    assert stem("джунгарами", "ru") == "джунгар"
    assert stem("khanates", "en") == stem("khanate", "en")
    assert stem("Hello", "xx") == "hello"


def test_tokenize_ml_keeps_years_and_drops_stopwords():
    kk = tokenize_ml("Қазақ хандығын 1465 жылы Керей мен Жәнібек құрды.")
    assert "1465" in kk and "хандық" in kk and "мен" not in kk
    ru = tokenize_ml("Казахское ханство основали Керей и Жанибек в 1465 году.")
    assert "ханств" in ru and "и" not in ru and "1465" in ru
    en = tokenize_ml("The Kazakh Khanate was founded by Kerei and Janibek.")
    assert en[:2] == ["kazakh", "khanat"] and "the" not in en


def test_tokenize_ml_matches_inflected_forms_across_documents():
    q = set(tokenize_ml("Қазақ хандығының негізін кім қалады?"))
    d = set(tokenize_ml("Қазақ хандықтың алғашқы ханы Керей болды."))
    assert {"қазақ", "хандық"} <= q & d


def test_tokenize_ml_latin_tokens_in_cyrillic_text():
    toks = tokenize_ml("Модель Llama отвечает на казахском", lang="ru")
    assert "llama" in toks


def test_token_ratio_offline_counters():
    texts = sample_texts()
    rows = token_ratio(texts, ["utf8-bytes", "chars"])
    by = {(r["tokenizer"], r["lang"]): r for r in rows}
    assert by[("utf8-bytes", "en")]["premium_vs_en"] == 1.0
    assert by[("utf8-bytes", "kk")]["tokens"] > by[("chars", "kk")]["tokens"]
    assert by[("utf8-bytes", "ru")]["premium_vs_en"] > 1.5
    assert count_words(texts["kk"]) < count_words(texts["en"])


def test_token_ratio_reports_missing_tokenizer(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    rows = token_ratio({"en": "a b"}, ["no/such-tokenizer", "chars"])
    assert "error" in rows[0] and rows[1]["tokens"] == 3


def test_parallel_sample_is_parallel():
    assert len({len(v) for v in PARALLEL_SAMPLE.values()}) == 1
    assert all(detect_language(s) == lang for lang, sents in PARALLEL_SAMPLE.items() for s in sents)


def test_answer_language():
    assert answer_language("Қазақ хандығын кім құрды?") == "kk"
    assert answer_language("Кто основал Казахское ханство?") == "ru"
    assert answer_language("Who founded the Kazakh Khanate?") == "en"
    assert answer_language("1465?") == "en"
    assert answer_language("Who founded the Kazakh Khanate?", preferred="kk") == "kk"
    assert answer_language("Кто основал ханство?", preferred="de") == "ru"


def test_language_instructions_are_in_their_own_language():
    for lang in ("ru", "kk"):
        assert detect_language(LANGUAGE_INSTRUCTION[lang]) == lang
        assert detect_language(ABSTAIN_MESSAGE[lang]) == lang
    assert detect_language(LANGUAGE_INSTRUCTION["en"]) == "en"


def test_with_language_adds_rule_and_instruction(fake_llm):
    msgs = [{"role": "system", "content": "You are a tutor."}, {"role": "user", "content": "Who was Ablai?"}]
    out = with_language(msgs, "kk")
    assert "Kazakh" in out[0]["content"] and out[-1]["content"].endswith(LANGUAGE_INSTRUCTION["kk"])
    assert msgs[0]["content"] == "You are a tutor."
    reply = fake_llm.chat(out)
    assert LANGUAGE_INSTRUCTION["kk"] in reply.text
    assert with_language([{"role": "user", "content": "q"}], "ru")[0]["role"] == "system"


def test_eval_set_schema():
    rows = [json.loads(line) for line in EVAL.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 90
    keys = {"id", "question", "answer", "sources", "type", "level", "lang", "group"}
    groups: dict[str, set[str]] = {}
    for r in rows:
        assert keys <= r.keys()
        assert r["type"] in {"fact", "date", "who", "compare", "why", "out_of_scope"}
        assert r["level"] in {"novice", "intermediate", "expert"}
        assert r["question"].strip() and r["answer"].strip()
        assert detect_language(r["question"]) == r["lang"], r["id"]
        assert bool(r["sources"]) == (r["type"] != "out_of_scope")
        groups.setdefault(r["group"], set()).add(r["lang"])
    assert len(groups) == 30 and all(v == {"en", "ru", "kk"} for v in groups.values())
    by_group: dict[str, set] = {}
    for r in rows:
        by_group.setdefault(r["group"], set()).add((r["type"], r["level"], len(r["sources"])))
    assert all(len(v) == 1 for v in by_group.values())


def test_document_ids_keep_cyrillic_titles_apart():
    from aitutor.ingest.web import slugify

    titles = ["Казахское ханство", "Толе-би", "Қазақ хандығы", "Төле би", "Nerva–Antonine dynasty"]
    slugs = [slugify(t) for t in titles]
    assert all(slugs) and len(set(slugs)) == len(slugs)
    assert slugify("Nerva–Antonine dynasty") == "nerva-antonine-dynasty"
    assert slugify("Gothic War (376–382)") == "gothic-war-376-382"
