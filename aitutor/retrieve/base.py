"""The retriever interface and the tokenizer shared by lexical retrievers."""
from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from ..types import Passage

TOKEN_RE = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)?", re.UNICODE)

STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        """a about above after again against all am an and any are as at be because been before being
        below between both but by can could did do does doing down during each few for from further had
        has have having he her here hers herself him himself his how i if in into is it its itself just
        me more most my myself no nor not now of off on once only or other our ours ourselves out over own
        same she should so some such than that the their theirs them themselves then there these they this
        those through to too under until up very was we were what when where which while who whom why will
        with would you your yours yourself yourselves""".split()
    ),
    "ru": frozenset(
        """и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне
        было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до
        вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя
        их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому этого
        какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно
        при наконец два об другой хоть после над больше тот через эти нас про всего них какая много разве
        три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им более всегда
        конечно всю между""".split()
    ),
}


def tokenize(text: str, lang: str = "en") -> list[str]:
    """Lowercase word tokens with stopwords removed; numbers such as years are kept."""
    stops = STOPWORDS.get(lang, frozenset())
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in stops]


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, k: int = 10) -> list[Passage]: ...


def ranked(chunks, scores, k: int, name: str) -> list[Passage]:
    """Turn parallel chunk and score sequences into the top-k passages, best first."""
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:k]
    return [Passage(chunk=chunks[i], score=float(scores[i]), rank=r, retriever=name) for r, i in enumerate(order, 1)]
