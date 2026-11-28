"""An LLM that scores tutor answers against a rubric and returns parseable JSON."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from ..llm import LLMClient, Message
from ..types import Answer

JUDGE_PROMPT = """You are a strict examiner checking answers given by a history tutor.
Score the ANSWER on three criteria, each an integer from 1 to 5.

faithful: is every factual claim supported by the SOURCES?
  5 = all claims supported; 3 = one claim unsupported or stretched; 1 = mostly unsupported or contradicts the sources.
  If there are no SOURCES, use null.
relevant: does the answer address the QUESTION at the learner's level?
  5 = directly and completely; 3 = partly or padded with off-topic text; 1 = does not address it.
correct: does the answer agree with the REFERENCE answer?
  5 = same facts (wording may differ); 3 = partly right or missing a key fact; 1 = wrong.
  If there is no REFERENCE, use null.

Judge content, not length or style. A short correct answer can score 5.
Return only JSON: {"faithful": int|null, "relevant": int, "correct": int|null, "rationale": "one or two sentences"}"""

JUDGE_REPAIR_PROMPT = "Your previous reply was not valid JSON. Reply again with only the JSON object."

CRITERIA = ("faithful", "relevant", "correct")
NAN = float("nan")


@dataclass
class Judgement:
    faithful: float
    relevant: float
    correct: float
    rationale: str

    @property
    def parsed(self) -> bool:
        return not all(math.isnan(getattr(self, c)) for c in CRITERIA)


def _scale(value) -> float:
    """Map a 1--5 rubric score to 0..1; ``None`` or junk becomes NaN."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return NAN
    if math.isnan(v):
        return NAN
    return (min(max(v, 1.0), 5.0) - 1.0) / 4.0


def parse_judgement(text: str) -> Judgement | None:
    """Read the judge's reply: JSON first (fences allowed), then ``key: n`` patterns."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    match = re.search(r"\{.*\}", cleaned, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict) and any(c in data for c in CRITERIA):
                return Judgement(*(_scale(data.get(c)) for c in CRITERIA), str(data.get("rationale", "")))
        except json.JSONDecodeError:
            pass
    found = {c: re.search(rf"{c}\w*\W{{1,4}}([1-5])\b", cleaned, re.I) for c in CRITERIA}
    if any(found.values()):
        return Judgement(*(_scale(m.group(1)) if m else NAN for m in found.values()), cleaned[:300])
    return None


def _context_block(answer: Answer, max_passages: int = 6, max_chars: int = 1200) -> str:
    if answer.meta.get("context"):
        return answer.meta["context"]
    if answer.passages:
        return "\n".join(f"[{i}] {p.chunk.text[:max_chars]}" for i, p in enumerate(answer.passages[:max_passages], 1))
    quotes = [f"[{c.marker}] {c.quote}" for c in answer.citations if c.quote]
    return "\n".join(quotes)


class LLMJudge:
    def __init__(self, llm: LLMClient, max_retries: int = 1, max_tokens: int = 300):
        self.llm = llm
        self.max_retries = max_retries
        self.max_tokens = max_tokens

    def build_messages(self, question: str, answer: Answer, reference: str | None = None) -> list[Message]:
        sources = _context_block(answer) or "(none)"
        user = (
            f"QUESTION:\n{question}\n\nSOURCES:\n{sources}\n\n"
            f"REFERENCE:\n{reference or '(none)'}\n\nANSWER:\n{answer.text}"
        )
        return [{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}]

    def judge(self, question: str, answer: Answer, reference: str | None = None) -> Judgement:
        messages = self.build_messages(question, answer, reference)
        reply = ""
        for _ in range(self.max_retries + 1):
            reply = self.llm.chat(messages, temperature=0.0, max_tokens=self.max_tokens, json_mode=True).text
            result = parse_judgement(reply)
            if result is not None:
                if not reference:
                    result.correct = NAN
                if not _context_block(answer):
                    result.faithful = NAN
                return result
            messages = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": JUDGE_REPAIR_PROMPT},
            ]
        return Judgement(NAN, NAN, NAN, f"unparseable judge output: {reply[:200]}")
