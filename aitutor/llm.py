"""One thin interface to every chat model the book uses.

Local servers (Ollama, vLLM, llama.cpp) and hosted providers all expose an
OpenAI-compatible ``/chat/completions`` endpoint, so a single HTTP client covers
them. ``FakeLLM`` makes tests and notebooks runnable without any model.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Protocol, TypedDict

import httpx

from .config import Settings, get_settings


class Message(TypedDict):
    role: str
    content: str


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0


class LLMClient(Protocol):
    model: str

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int = 800,
        json_mode: bool = False,
    ) -> LLMResponse: ...

    def stream(
        self, messages: list[Message], *, temperature: float = 0.0, max_tokens: int = 800
    ) -> Iterator[str]: ...


_THINK_BLOCK = re.compile(r"^.*?</think>\s*", re.S)


def strip_reasoning(text: str) -> str:
    """Remove a reasoning trace that some servers leak into the answer text (everything up to ``</think>``)."""
    return _THINK_BLOCK.sub("", text, count=1) if "</think>" in text else text


class OpenAICompatibleClient:
    def __init__(self, base_url: str, model: str, api_key: str = "none", timeout: float = 120.0,
                 reasoning_effort: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._http = httpx.Client(timeout=timeout)

    def _payload(self, messages, temperature, max_tokens, **extra):
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        body.update(extra)
        return body

    def chat(self, messages, *, temperature=0.0, max_tokens=800, json_mode=False) -> LLMResponse:
        extra = {"response_format": {"type": "json_object"}} if json_mode else {}
        t0 = time.perf_counter()
        r = self._http.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers,
            json=self._payload(messages, temperature, max_tokens, **extra),
        )
        r.raise_for_status()
        data = r.json()
        return LLMResponse(
            text=strip_reasoning(data["choices"][0]["message"]["content"] or ""),
            model=data.get("model", self.model),
            usage={k: int(v) for k, v in (data.get("usage") or {}).items() if isinstance(v, (int, float))},
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    def stream(self, messages, *, temperature=0.0, max_tokens=800) -> Iterator[str]:
        with self._http.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            headers=self._headers,
            json=self._payload(messages, temperature, max_tokens, stream=True),
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                delta = json.loads(chunk)["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta


Responder = Callable[[list[Message]], str]


class FakeLLM:
    """Deterministic stand-in for a chat model.

    Pass ``responses`` (returned in order, last one repeated) or a ``responder``
    function that sees the messages. With neither, it echoes the last user message.
    """

    def __init__(self, responses: list[str] | None = None, responder: Responder | None = None, model: str = "fake"):
        self.model = model
        self._responses = list(responses or [])
        self._responder = responder
        self.calls: list[list[Message]] = []

    def _next(self, messages: list[Message]) -> str:
        self.calls.append(messages)
        if self._responder:
            return self._responder(messages)
        if self._responses:
            return self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

    def chat(self, messages, *, temperature=0.0, max_tokens=800, json_mode=False) -> LLMResponse:
        text = self._next(messages)
        prompt_tokens = sum(len(m["content"].split()) for m in messages)
        return LLMResponse(
            text=text,
            model=self.model,
            usage={"prompt_tokens": prompt_tokens, "completion_tokens": len(text.split())},
        )

    def stream(self, messages, *, temperature=0.0, max_tokens=800) -> Iterator[str]:
        for word in self._next(messages).split(" "):
            yield word + " "


def get_client(settings: Settings | None = None) -> LLMClient:
    s = settings or get_settings()
    return OpenAICompatibleClient(s.llm_base_url, s.llm_model, s.llm_api_key,
                                  reasoning_effort=s.llm_reasoning_effort or None)
