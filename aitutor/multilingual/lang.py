"""Language detection for English, Russian and Kazakh by script and letters."""
from __future__ import annotations

import re

KAZAKH_LETTERS = frozenset("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
UKRAINIAN_LETTERS = frozenset("їєґЇЄҐ")

KK_MARKERS = frozenset(
    "және мен бен пен бұл осы сол ол кім қашан қандай қай неше неге қалай үшін деп еді болды "
    "жылы жылдары хандығы туралы ма ме ба бе па пе".split()
)
RU_MARKERS = frozenset(
    "и в во не что как кто когда где почему это был была были на с со по из за для от "
    "году года ханство о об".split()
)
EN_MARKERS = frozenset(
    "the a an and of in on to was were is are who what when why how which did does by for".split()
)

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def script_profile(text: str) -> dict[str, int]:
    """Count Latin, Cyrillic and Kazakh-specific letters in ``text``."""
    latin = cyrillic = kazakh = ukrainian = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if "a" <= ch.lower() <= "z":
            latin += 1
        elif "\u0400" <= ch <= "\u04ff":
            cyrillic += 1
            if ch in KAZAKH_LETTERS:
                kazakh += 1
            elif ch in UKRAINIAN_LETTERS:
                ukrainian += 1
    return {"latin": latin, "cyrillic": cyrillic, "kazakh": kazakh, "ukrainian": ukrainian}


def detect_language(text: str) -> str:
    """Return "kk", "ru", "en" or "other".

    Script decides Latin versus Cyrillic; inside Cyrillic, the letters
    ә ғ қ ң ө ұ ү һ і (absent from Russian) and a few function words decide
    between Kazakh and Russian.
    """
    p = script_profile(text)
    words = [w.lower() for w in _WORD.findall(text)]
    if p["latin"] == 0 and p["cyrillic"] == 0:
        return "other"
    if p["cyrillic"] >= p["latin"]:
        if p["ukrainian"]:
            return "other"
        kk_votes = sum(w in KK_MARKERS for w in words)
        ru_votes = sum(w in RU_MARKERS for w in words)
        share = p["kazakh"] / p["cyrillic"]
        if share >= 0.05 or kk_votes > ru_votes or (p["kazakh"] and kk_votes >= ru_votes):
            return "kk"
        return "ru"
    if any(w in EN_MARKERS for w in words) or len(words) <= 3:
        return "en"
    return "other"
