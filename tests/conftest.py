import pytest

from aitutor.llm import FakeLLM
from aitutor.types import Chunk

ROME = [
    ("gibbon-1-p12", "Augustus", 12,
     "Augustus, the first emperor, governed Rome from 27 BC until his death in AD 14. "
     "He kept the forms of the Republic while holding supreme power."),
    ("gibbon-1-p45", "The Antonines", 45,
     "The period of the five good emperors, from Nerva to Marcus Aurelius, was described by "
     "Gibbon as the time in which the condition of the human race was most happy and prosperous."),
    ("gibbon-2-p88", "Constantine", 88,
     "Constantine founded Constantinople in AD 330 on the site of Byzantium, "
     "and the city became the capital of the Eastern Roman Empire."),
    ("wiki-fall-1", "Fall of the Western Roman Empire", None,
     "In AD 476 Odoacer deposed Romulus Augustulus, an event traditionally taken as the end "
     "of the Western Roman Empire."),
    ("wiki-hadrian-1", "Hadrian's Wall", None,
     "Hadrian's Wall was begun in AD 122 in the province of Britannia during the reign of the emperor Hadrian."),
]


@pytest.fixture
def rome_chunks() -> list[Chunk]:
    return [
        Chunk(id=cid, doc_id=cid.rsplit("-", 1)[0], text=text, source=src, page=page)
        for cid, src, page, text in ROME
    ]


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
