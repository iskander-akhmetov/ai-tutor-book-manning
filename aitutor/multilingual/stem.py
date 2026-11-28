"""Stemming and tokenization for English, Russian and Kazakh lexical search."""
from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

from .lang import detect_language

BACK_VOWELS = frozenset("аоұыя")
FRONT_VOWELS = frozenset("әеөүіэ")
VOWELS = BACK_VOWELS | FRONT_VOWELS | frozenset("иуюё")

# Stripped right to left: case, then possessive, then plural (root+PL+POSS+CASE).
KK_CASE = (
    "ның", "нің", "дың", "дің", "тың", "тің",
    "ға", "ге", "қа", "ке", "на", "не",
    "ны", "ні", "ды", "ді", "ты", "ті",
    "нда", "нде", "да", "де", "та", "те",
    "нан", "нен", "дан", "ден", "тан", "тен",
    "менен", "мен", "бен", "пен",
    "ндағы", "ндегі", "дағы", "дегі", "тағы", "тегі",
    "н",
)
# First and second person singular (-ым, -ың, ...) are left out: rare in
# encyclopedic text, and they would cut names such as Қасым.
KK_POSSESSIVE = ("ымыз", "іміз", "мыз", "міз", "сы", "сі", "ы", "і")
KK_PLURAL = ("лар", "лер", "дар", "дер", "тар", "тер")
KK_ALTERNATION = {"ғ": "қ", "г": "к", "б": "п"}
KK_NO_HARMONY = frozenset({"менен", "мен", "бен", "пен"})
MIN_STEM = 3

STOPWORDS = {
    "en": frozenset(
        "a an the and or of in on at to for from by with was were is are be been it its this that "
        "these those as who what when where why how which did does do".split()
    ),
    "ru": frozenset(
        "и в во не что он она они оно на я с со как а то все так его но да ты к у же вы за бы по "
        "только ее мне было вот от меня о из ему ли если уже или ни быть был была были него до "
        "кто когда где почему какой какая какие это этот эта при для".split()
    ),
    "kk": frozenset(
        "және мен бен пен да де та те бұл осы сол ол олар біз сіз мен үшін деп еді болды бір ал "
        "бірақ немесе кім не қашан қай қандай қалай неше неге ма ме ба бе па пе ғой ғана".split()
    ),
}

_TOKEN = re.compile(r"[^\W\d_]+(?:[-'][^\W\d_]+)*|\d+", re.UNICODE)


@lru_cache(maxsize=None)
def _snowball(lang: str):
    return snowballstemmer.stemmer({"en": "english", "ru": "russian"}[lang])


def _last_vowel(s: str) -> str | None:
    return next((c for c in reversed(s) if c in VOWELS), None)


def _harmonic(stem: str, suffix: str) -> bool:
    """True if the suffix vowel agrees with the stem's last vowel (back/front)."""
    sv = next((c for c in suffix if c in BACK_VOWELS or c in FRONT_VOWELS), None)
    lv = _last_vowel(stem)
    if sv is None or lv is None or lv not in BACK_VOWELS | FRONT_VOWELS:
        return True
    return (sv in BACK_VOWELS) == (lv in BACK_VOWELS)


def _strip_one(word: str, suffixes: tuple[str, ...]) -> str:
    for suf in sorted(suffixes, key=len, reverse=True):
        if not word.endswith(suf):
            continue
        stem = word[: -len(suf)]
        if len(stem) < MIN_STEM or not any(c in VOWELS for c in stem):
            continue
        if suf == "н" and not stem.endswith(("ы", "і")):
            continue
        if suf not in KK_NO_HARMONY and not _harmonic(stem, suf):
            continue
        if suf[0] in VOWELS and stem[-1] in KK_ALTERNATION:
            stem = stem[:-1] + KK_ALTERNATION[stem[-1]]
        return stem
    return word


def kazakh_stem(token: str) -> str:
    """Rule-based Kazakh suffix stripper: case, then possessive, then plural.

    Handles vowel harmony (back/front variants) and the final ғ/қ, г/к, б/п
    alternation. Derivational suffixes such as -лық/-лік are kept on purpose.
    """
    word = token.lower()
    for group in (KK_CASE, KK_POSSESSIVE, KK_PLURAL):
        word = _strip_one(word, group)
    return word


def stem(token: str, lang: str) -> str:
    """Stem one token: Snowball for English and Russian, rules for Kazakh."""
    token = token.lower()
    if lang == "kk":
        return kazakh_stem(token)
    if lang in ("en", "ru"):
        return _snowball(lang).stemWord(token)
    return token


def _token_lang(token: str, text_lang: str) -> str:
    if token.isdigit():
        return "num"
    if "a" <= token[0] <= "z":
        return "en"
    return text_lang if text_lang in ("ru", "kk") else "ru"


def tokenize_ml(text: str, lang: str | None = None) -> list[str]:
    """Lowercase, split, drop stopwords and stem each token by its language.

    The text language is detected once; Latin tokens inside Cyrillic text are
    stemmed as English, and numbers (years) are kept as they are.
    """
    text_lang = lang or detect_language(text)
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        tl = _token_lang(tok, text_lang)
        if tl == "num":
            out.append(tok)
            continue
        if tok in STOPWORDS.get(tl, ()):
            continue
        out.append(stem(tok, tl))
    return out
