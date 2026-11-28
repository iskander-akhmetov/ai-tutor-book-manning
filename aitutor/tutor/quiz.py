"""Quiz items grounded in course passages: generation, validation, timeline ordering."""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass, field

from ..llm import LLMClient, Message
from ..types import Chunk, Passage

KINDS = ("mcq", "short", "order", "cause")
BLOOM_LEVELS = ("remember", "understand", "apply", "analyze", "evaluate", "create")
LEVEL_TO_BLOOM = {
    "novice": ("remember", "understand"),
    "intermediate": ("understand", "apply", "analyze"),
    "expert": ("analyze", "evaluate"),
}
BANNED_OPTIONS = ("all of the above", "none of the above", "both a and b", "all of these", "none of these")
ORDER_SEP = " | "
SUPPORT_THRESHOLD = 0.6

QUIZ_PROMPT = """You write quiz questions for a history course. Use ONLY the numbered passages below.
Every question must be answerable from a single passage, and you must name that passage's id.

Write {n} items. Allowed kinds: {kinds}.
- "mcq": one question, exactly 4 options, exactly one correct. Distractors must be plausible
  (same type as the answer: names with names, dates with dates), clearly wrong according to the
  passage, similar in length to the correct option. Never use "all of the above" or "none of the above".
- "short": a question answered in one or two sentences; "answer" is the model answer.
- "order": 3 to 5 events from the passages; "options" lists the events, "answer" lists the same
  events in chronological order joined by " | ".
- "cause": a why/what-led-to question about a cause and its effect, answered in one or two sentences.
Set "difficulty" to a Bloom level: remember, understand, apply, analyze, evaluate.
"answer" must copy the key words of the passage. "explanation" says in one sentence why the answer
is correct and quotes the passage.

Passages:
{passages}

Return JSON only:
{{"items": [{{"kind": "mcq", "question": "...", "options": ["...", "...", "...", "..."],
"answer": "...", "explanation": "...", "source_chunk_ids": ["..."], "difficulty": "remember"}}]}}"""

_STOP = set(
    "a an and are as at be been but by did do does for from had has have he her his in into is it its "
    "of on or she so than that the their them then there these they this to was were what when where "
    "which who whom why will with would not no yes also about after before during until".split()
)


@dataclass
class QuizItem:
    id: str
    kind: str
    question: str
    options: list[str]
    answer: str
    explanation: str
    source_chunk_ids: list[str]
    difficulty: str
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def content_tokens(text: str) -> list[str]:
    """Lowercased word and number tokens without stopwords."""
    return [t for t in re.findall(r"[a-z]+|\d+", text.lower()) if t not in _STOP and (len(t) > 2 or t.isdigit())]


def support(claim: str, source_text: str) -> float:
    """Share of the claim's content tokens that occur in the source (numbers must all occur)."""
    claim_toks = content_tokens(claim)
    if not claim_toks:
        return 0.0
    src = set(content_tokens(source_text))
    if any(t.isdigit() and t not in src for t in claim_toks):
        return 0.0
    return sum(t in src for t in claim_toks) / len(claim_toks)


def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower().rstrip("."))


def _item_id(question: str) -> str:
    return "q-" + hashlib.sha1(question.encode("utf-8")).hexdigest()[:10]


def validate_item(item: QuizItem, chunks_by_id: dict[str, Chunk]) -> list[str]:
    """Return the problems found in an item; an empty list means the item is usable."""
    problems: list[str] = []
    if item.kind not in KINDS:
        return [f"unknown kind {item.kind!r}"]
    if len(item.question.strip()) < 10:
        problems.append("question too short")
    if item.difficulty not in BLOOM_LEVELS:
        problems.append(f"difficulty {item.difficulty!r} is not a Bloom level")
    if not item.explanation.strip():
        problems.append("missing explanation")
    unknown = [c for c in item.source_chunk_ids if c not in chunks_by_id]
    if not item.source_chunk_ids or unknown:
        problems.append(f"unknown or missing source chunk ids {unknown}")
        return problems
    source = " ".join(chunks_by_id[c].text for c in item.source_chunk_ids)
    if item.kind in ("mcq", "order") or item.options:
        problems += _check_options(item)
    claims = item.options if item.kind == "order" else [item.answer]
    for claim in claims:
        if support(claim, source) < SUPPORT_THRESHOLD:
            problems.append(f"not supported by the source: {claim[:60]!r}")
    if item.kind != "order" and normalize_text(item.answer) and normalize_text(item.answer) in normalize_text(item.question):
        problems.append("question gives away the answer")
    return problems


def _check_options(item: QuizItem) -> list[str]:
    problems = []
    opts = [normalize_text(o) for o in item.options]
    if not 3 <= len(opts) <= 5:
        problems.append(f"needs 3-5 options, got {len(opts)}")
    if len(set(opts)) != len(opts):
        problems.append("duplicate options")
    if any(b in o for o in opts for b in BANNED_OPTIONS):
        problems.append("banned option such as 'all of the above'")
    if item.kind == "order":
        order = [normalize_text(o) for o in item.answer.split(ORDER_SEP.strip())]
        if sorted(order) != sorted(opts):
            problems.append("answer is not a permutation of the options")
        return problems
    hits = sum(o == normalize_text(item.answer) for o in opts)
    if hits != 1:
        problems.append(f"answer must match exactly one option, matches {hits}")
    others = [len(o) for o in opts if o != normalize_text(item.answer)]
    if hits == 1 and others and len(normalize_text(item.answer)) > 2 * max(others):
        problems.append("correct option is much longer than the distractors")
    return problems


def _render_passages(passages: list[Passage]) -> str:
    return "\n\n".join(f"[{p.chunk.id}] ({p.chunk.source}) {p.chunk.text}" for p in passages)


def parse_json_object(text: str) -> dict | None:
    """Extract the first JSON object from a model reply (tolerates code fences and prose)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                try:
                    obj = json.loads(text[start : i + 1])
                    return obj if isinstance(obj, dict) else None
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    return None


def item_from_dict(d: dict) -> QuizItem:
    """Coerce one raw model item into a QuizItem; letter answers ("B") become option text."""
    options = [str(o).strip() for o in d.get("options") or []]
    answer = d.get("answer", "")
    if isinstance(answer, list):
        answer = ORDER_SEP.join(str(a).strip() for a in answer)
    answer = str(answer).strip()
    m = re.fullmatch(r"\(?([A-Ea-e])\)?", answer)
    if options and m and d.get("kind") == "mcq":
        idx = ord(m.group(1).upper()) - ord("A")
        if idx < len(options):
            answer = options[idx]
    question = str(d.get("question", "")).strip()
    ids = d.get("source_chunk_ids") or d.get("sources") or []
    return QuizItem(
        id=_item_id(question),
        kind=str(d.get("kind", "")).strip().lower(),
        question=question,
        options=options,
        answer=answer,
        explanation=str(d.get("explanation", "")).strip(),
        source_chunk_ids=[str(i) for i in (ids if isinstance(ids, list) else [ids])],
        difficulty=str(d.get("difficulty", "")).strip().lower(),
    )


def generate_quiz(
    passages: list[Passage], llm: LLMClient, n: int = 5, kinds: tuple[str, ...] = ("mcq", "short", "order")
) -> list[QuizItem]:
    """Ask the model for grounded items as JSON, validate each one, drop the invalid ones."""
    if not passages:
        return []
    chunks_by_id = {p.chunk.id: p.chunk for p in passages}
    prompt = QUIZ_PROMPT.format(n=n, kinds=", ".join(kinds), passages=_render_passages(passages))
    messages: list[Message] = [{"role": "user", "content": prompt}]
    reply = llm.chat(messages, temperature=0.3, max_tokens=1500, json_mode=True).text
    data = parse_json_object(reply) or {}
    items, seen = [], set()
    for raw in data.get("items", []):
        if not isinstance(raw, dict):
            continue
        item = item_from_dict(raw)
        if item.kind not in kinds or normalize_text(item.question) in seen:
            continue
        problems = validate_item(item, chunks_by_id)
        if problems:
            continue
        seen.add(normalize_text(item.question))
        items.append(item)
    return items[:n]


def format_year(year: int) -> str:
    return f"{-year} BC" if year < 0 else f"AD {year}"


def ordering_item_from_timeline(events: list[tuple[int, str, str]], n: int = 4) -> QuizItem:
    """Build a timeline-ordering item from (year, chunk_id, sentence) events, without an LLM."""
    by_year: dict[int, tuple[int, str, str]] = {}
    for ev in sorted(events):
        by_year.setdefault(ev[0], ev)
    distinct = list(by_year.values())
    if len(distinct) < 3:
        raise ValueError("need at least three events with different years")
    n = max(3, min(n, len(distinct)))
    step = (len(distinct) - 1) / (n - 1)
    chosen = [distinct[round(i * step)] for i in range(n)]
    chrono = [s for _, _, s in chosen]
    seed = int(hashlib.sha1("".join(chrono).encode("utf-8")).hexdigest(), 16) % 2**32
    shown = chrono[:]
    random.Random(seed).shuffle(shown)
    if shown == chrono:
        shown = shown[1:] + shown[:1]
    explanation = "; ".join(f"{format_year(y)}: {s}" for y, _, s in chosen)
    return QuizItem(
        id=_item_id("order:" + "|".join(chrono)),
        kind="order",
        question="Put these events in chronological order, earliest first.",
        options=shown,
        answer=ORDER_SEP.join(chrono),
        explanation=explanation,
        source_chunk_ids=list(dict.fromkeys(cid for _, cid, _ in chosen)),
        difficulty="understand",
        meta={"years": [y for y, _, _ in chosen]},
    )
