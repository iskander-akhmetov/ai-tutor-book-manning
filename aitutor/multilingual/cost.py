"""Tokenization cost of the same content in English, Russian and Kazakh."""
from __future__ import annotations

import re
from typing import Callable

PARALLEL_SAMPLE: dict[str, list[str]] = {
    "en": [
        "The Kazakh Khanate was founded around 1465 by Kerei and Janibek.",
        "They led their people from the Uzbek Khanate of Abulkhair to the valley of the Chu River.",
        "Under Kasym Khan the population of the khanate exceeded one million people.",
        "Tauke Khan is remembered for the code of laws known as Zhety Zhargy.",
        "In the eighteenth century the Kazakhs fought long wars against the Dzungars.",
        "Ablai Khan united the three zhuzes and conducted a careful foreign policy between Russia and China.",
        "Kazakhstan declared its independence on 16 December 1991.",
        "Students often ask why the khanate was divided into three zhuzes.",
    ],
    "ru": [
        "Казахское ханство было основано около 1465 года Кереем и Жанибеком.",
        "Они увели свой народ из Узбекского ханства Абулхаира в долину реки Чу.",
        "При Касым-хане население ханства превысило один миллион человек.",
        "Тауке-хана помнят благодаря своду законов, известному как «Жеты жаргы».",
        "В восемнадцатом веке казахи вели долгие войны с джунгарами.",
        "Абылай-хан объединил три жуза и проводил осторожную внешнюю политику между Россией и Китаем.",
        "Казахстан провозгласил независимость 16 декабря 1991 года.",
        "Студенты часто спрашивают, почему ханство было разделено на три жуза.",
    ],
    "kk": [
        "Қазақ хандығын шамамен 1465 жылы Керей мен Жәнібек құрды.",
        "Олар өз халқын Әбілқайырдың Өзбек хандығынан Шу өзенінің аңғарына алып кетті.",
        "Қасым ханның тұсында хандық халқының саны бір миллион адамнан асты.",
        "Тәуке хан «Жеті жарғы» деп аталатын заңдар жинағымен есте қалды.",
        "Он сегізінші ғасырда қазақтар жоңғарлармен ұзақ соғыстар жүргізді.",
        "Абылай хан үш жүзді біріктіріп, Ресей мен Қытай арасында сақ сыртқы саясат жүргізді.",
        "Қазақстан 1991 жылғы 16 желтоқсанда тәуелсіздігін жариялады.",
        "Студенттер хандықтың неліктен үш жүзге бөлінгенін жиі сұрайды.",
    ],
}

_WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)


def count_words(text: str) -> int:
    return len(_WORD.findall(text))


def _load_counter(name: str) -> Callable[[str], int]:
    if name == "utf8-bytes":
        return lambda t: len(t.encode("utf-8"))
    if name == "chars":
        return len
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    return lambda t: len(tok.encode(t, add_special_tokens=False))


def token_ratio(texts: dict[str, str], tokenizer_names: list[str]) -> list[dict]:
    """Tokens per word for each language and tokenizer.

    ``texts`` maps a language code to parallel text. Besides Hugging Face
    tokenizer names, "utf8-bytes" and "chars" work without any download.
    Each row also carries ``premium_vs_en``: tokens relative to the English text.
    """
    rows: list[dict] = []
    for name in tokenizer_names:
        try:
            counter = _load_counter(name)
        except Exception as exc:  # gated, offline or missing package
            rows.append({"tokenizer": name, "error": f"{type(exc).__name__}: {exc}"[:200]})
            continue
        counts = {lang: counter(text) for lang, text in texts.items()}
        for lang, text in texts.items():
            words = count_words(text)
            rows.append({
                "tokenizer": name,
                "lang": lang,
                "words": words,
                "tokens": counts[lang],
                "tokens_per_word": round(counts[lang] / max(words, 1), 2),
                "premium_vs_en": round(counts[lang] / counts["en"], 2) if counts.get("en") else None,
            })
    return rows


def sample_texts() -> dict[str, str]:
    """The parallel sample joined into one text per language."""
    return {lang: " ".join(sents) for lang, sents in PARALLEL_SAMPLE.items()}
