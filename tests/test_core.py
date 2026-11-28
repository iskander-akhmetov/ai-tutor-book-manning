from aitutor.llm import FakeLLM
from aitutor.types import Answer, Chunk


def test_chunk_roundtrip(rome_chunks):
    c = rome_chunks[0]
    assert Chunk.from_dict(c.to_dict()) == c


def test_fake_llm_scripted():
    llm = FakeLLM(responses=["one", "two"])
    msgs = [{"role": "user", "content": "hi"}]
    assert llm.chat(msgs).text == "one"
    assert llm.chat(msgs).text == "two"
    assert llm.chat(msgs).text == "two"
    assert len(llm.calls) == 3


def test_answer_badge():
    assert Answer(text="x", source="model").badge.startswith("Model knowledge")
