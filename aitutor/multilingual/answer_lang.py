"""Answer in the learner's language while citing sources in any language."""
from __future__ import annotations

from ..llm import Message
from .lang import detect_language

SUPPORTED = ("en", "ru", "kk")

LANGUAGE_INSTRUCTION: dict[str, str] = {
    "en": "Answer in English.",
    "ru": "Отвечай на русском языке.",
    "kk": "Қазақ тілінде жауап бер.",
}

LANGUAGE_NAME: dict[str, str] = {"en": "English", "ru": "Russian", "kk": "Kazakh"}

NOT_COVERED: dict[str, str] = {
    "en": "The course materials do not cover",
    "ru": "В материалах курса нет",
    "kk": "Курс материалдарында",
}

CROSS_LINGUAL_PROMPT = (
    "The numbered sources below may be written in English, Russian or Kazakh. "
    "Write the whole answer in {language}, whatever the language of the sources or of earlier turns. "
    "Translate facts faithfully; do not add facts that are not in the sources. "
    "Keep every citation marker such as [1] or [2] exactly as given, after the sentence it supports. "
    "Spell personal and place names in the usual form for {language}. "
    "If you say that the course materials do not cover part of the question, write that sentence in "
    "{language} too, starting with \"{not_covered}\". "
    "{instruction}"
)

ABSTAIN_MESSAGE: dict[str, str] = {
    "en": "The course materials do not cover this question.",
    "ru": "В материалах курса нет ответа на этот вопрос.",
    "kk": "Курс материалдарында бұл сұраққа жауап жоқ.",
}


def answer_language(query: str, preferred: str | None = None) -> str:
    """Pick the answer language.

    An explicit learner setting (``preferred``) wins; otherwise the language
    of the question; English when the question is undecidable (names, years).
    """
    if preferred in SUPPORTED:
        return preferred
    lang = detect_language(query)
    return lang if lang in SUPPORTED else "en"


def language_system_prompt(lang: str) -> str:
    return CROSS_LINGUAL_PROMPT.format(language=LANGUAGE_NAME[lang], instruction=LANGUAGE_INSTRUCTION[lang],
                                       not_covered=NOT_COVERED[lang])


def with_language(messages: list[Message], lang: str) -> list[Message]:
    """Append the language rule to the system message (or add one) and repeat the
    short native instruction at the end of the last user turn."""
    rule = language_system_prompt(lang)
    out = [dict(m) for m in messages]
    if out and out[0]["role"] == "system":
        out[0]["content"] = out[0]["content"].rstrip() + "\n\n" + rule
    else:
        out.insert(0, {"role": "system", "content": rule})
    for m in reversed(out):
        if m["role"] == "user":
            m["content"] = m["content"].rstrip() + "\n\n" + LANGUAGE_INSTRUCTION[lang]
            break
    return out  # type: ignore[return-value]
