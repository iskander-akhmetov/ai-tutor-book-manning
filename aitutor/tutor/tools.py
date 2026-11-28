"""Tool calling with a plain-text JSON protocol that works with any chat model.

The model asks for a tool by replying with a single JSON object such as
``{"tool": "search_course", "arguments": {"query": "Odoacer"}}``. The loop
validates the call, runs the Python function, feeds the result back as a
message and stops when the model answers in plain text or the step limit is hit.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from ..llm import LLMClient, Message
from .memory import Card, LearnerStore, sm2_update

if TYPE_CHECKING:
    from ..retrieve.base import Retriever

MAX_RESULT_CHARS = 2000
STEP_LIMIT_FALLBACK = "I could not finish looking this up. Could you rephrase or narrow the question?"
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}


class ToolCallError(ValueError):
    """The model tried to call a tool but the call is unusable."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., Any]

    def spec(self) -> str:
        props = self.parameters.get("properties", {})
        required = set(self.parameters.get("required", []))
        args = ", ".join(
            f'"{k}": {v.get("type", "string")}{"" if k in required else " (optional)"} - {v.get("description", "")}'
            for k, v in props.items()
        )
        return f"- {self.name}: {self.description} Arguments: {{{args}}}"


TOOL_PROMPT = """You are a history tutor that can use tools before answering.
Available tools:
{tools}

To call a tool, reply with exactly one JSON object and nothing else, for example:
{{"tool": "search_course", "arguments": {{"query": "who deposed Romulus Augustulus"}}}}
You will then receive a message that starts with TOOL_RESULT or TOOL_ERROR.
Call one tool per reply and only the tools listed above.
When you have what you need, answer the learner in plain text with no JSON."""


def parse_tool_call(text: str) -> dict | None:
    """Return {"tool", "arguments"} if ``text`` is a tool call, None if it is a plain answer."""
    if '"tool"' not in text:
        return None
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = body.find("{"), body.rfind("}")
    if start < 0:
        raise ToolCallError("no JSON object found")
    try:
        call = json.loads(body[start:end + 1] if end > start else body[start:])
    except json.JSONDecodeError as e:
        raise ToolCallError(f"malformed JSON: {e.msg}") from None
    if not isinstance(call, dict) or not isinstance(call.get("tool"), str):
        raise ToolCallError('expected {"tool": "<name>", "arguments": {...}}')
    args = call.get("arguments", {})
    if not isinstance(args, dict):
        raise ToolCallError("arguments must be a JSON object")
    return {"tool": call["tool"], "arguments": args}


def validate_arguments(tool: Tool, args: dict) -> dict:
    """Check required, unknown and wrongly typed arguments; coerce numeric strings."""
    props = tool.parameters.get("properties", {})
    missing = [k for k in tool.parameters.get("required", []) if k not in args]
    unknown = [k for k in args if k not in props]
    if missing or unknown:
        raise ToolCallError(f"{tool.name}: missing {missing}, unknown {unknown}")
    clean = {}
    for k, v in args.items():
        kind = props[k].get("type", "string")
        if kind == "integer" and isinstance(v, str) and v.strip().lstrip("-").isdigit():
            v = int(v)
        expected = _TYPES.get(kind, object)
        if not isinstance(v, expected) or (kind in ("integer", "number") and isinstance(v, bool)):
            raise ToolCallError(f"{tool.name}: argument {k!r} must be {kind}")
        clean[k] = v
    return clean


def _with_tool_prompt(messages: list[Message], tools: list[Tool]) -> list[Message]:
    prompt = TOOL_PROMPT.format(tools="\n".join(t.spec() for t in tools))
    if messages and messages[0]["role"] == "system":
        return [{"role": "system", "content": messages[0]["content"] + "\n\n" + prompt}] + list(messages[1:])
    return [{"role": "system", "content": prompt}] + list(messages)


def run_tool_loop(llm: LLMClient, tools: list[Tool], messages: list[Message],
                  max_steps: int = 4) -> tuple[str, list[dict]]:
    """Let the model call tools up to ``max_steps`` times; return the final text and a trace."""
    by_name = {t.name: t for t in tools}
    convo = _with_tool_prompt(messages, tools)
    trace: list[dict] = []
    for step in range(1, max_steps + 1):
        reply = llm.chat(convo).text
        try:
            call = parse_tool_call(reply)
            if call is None:
                return reply.strip(), trace
            tool = by_name.get(call["tool"])
            if tool is None:
                raise ToolCallError(f"unknown tool {call['tool']!r}; use one of {sorted(by_name)}")
            args = validate_arguments(tool, call["arguments"])
        except ToolCallError as e:
            trace.append({"step": step, "error": str(e), "raw": reply[:200]})
            convo += [{"role": "assistant", "content": reply},
                      {"role": "user", "content": f"TOOL_ERROR: {e}. Reply with a valid tool call or a plain answer."}]
            continue
        try:
            result = tool.func(**args)
            feedback = f"TOOL_RESULT {tool.name}: " + json.dumps(result, ensure_ascii=False, default=str)[:MAX_RESULT_CHARS]
            trace.append({"step": step, "tool": tool.name, "arguments": args, "result": result})
        except Exception as e:  # a failing tool must not crash the conversation
            feedback = f"TOOL_ERROR: {tool.name} failed: {e}"
            trace.append({"step": step, "tool": tool.name, "arguments": args, "error": str(e)})
        convo += [{"role": "assistant", "content": reply}, {"role": "user", "content": feedback}]
    convo.append({"role": "user", "content": "Step limit reached. Answer the learner now in plain text, without tools."})
    final = llm.chat(convo).text
    trace.append({"step": max_steps + 1, "stopped": "max_steps"})
    try:
        if parse_tool_call(final) is None:
            return final.strip(), trace
    except ToolCallError:
        pass
    return STEP_LIMIT_FALLBACK, trace


def default_tools(store: LearnerStore, retriever: "Retriever", learner_id: str) -> list[Tool]:
    """get_profile, search_course and schedule_review, bound to one learner."""

    def get_profile() -> dict:
        return store.get_profile(learner_id)

    def search_course(query: str, k: int = 3) -> list[dict]:
        k = max(1, min(k, 5))
        return [{"chunk_id": p.chunk.id, "source": p.chunk.source, "page": p.chunk.page, "text": p.chunk.text[:500]}
                for p in retriever.search(query, k=k)]

    def schedule_review(item_id: str, quality: int) -> dict:
        card = store.get_card(learner_id, item_id) or Card(learner_id, item_id)
        card = sm2_update(card, quality)
        store.save_card(card)
        return {"item_id": item_id, "interval_days": card.interval_days, "due": card.due.date().isoformat()}

    return [
        Tool("get_profile", "Read the current learner's level, language, topics covered, mastery and due reviews.",
             {"type": "object", "properties": {}, "required": []}, get_profile),
        Tool("search_course", "Search the course materials and return the best passages with their sources.",
             {"type": "object",
              "properties": {"query": {"type": "string", "description": "what to look for"},
                             "k": {"type": "integer", "description": "number of passages, 1-5"}},
              "required": ["query"]}, search_course),
        Tool("schedule_review", "Schedule a spaced-repetition review of a topic or quiz item for the learner.",
             {"type": "object",
              "properties": {"item_id": {"type": "string", "description": "quiz item id or 'topic:<name>'"},
                             "quality": {"type": "integer", "description": "recall quality 0-5 (0-2 = forgot)"}},
              "required": ["item_id", "quality"]}, schedule_review),
    ]
