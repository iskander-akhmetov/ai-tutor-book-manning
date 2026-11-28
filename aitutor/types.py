"""Data types shared by every part of the tutor."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

AnswerSource = Literal["corpus", "model", "web"]
Level = Literal["novice", "intermediate", "expert"]


@dataclass
class PageText:
    page: int
    text: str


@dataclass
class Document:
    id: str
    title: str
    pages: list[PageText]
    source_path: str | None = None
    url: str | None = None
    lang: str = "en"
    license: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    source: str
    page: int | None = None
    section: str | None = None
    lang: str = "en"
    url: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(**d)


@dataclass
class Passage:
    chunk: Chunk
    score: float
    rank: int = 0
    retriever: str = ""


@dataclass
class Citation:
    marker: int
    chunk_id: str | None
    source: str
    page: int | None = None
    url: str | None = None
    quote: str | None = None


@dataclass
class Answer:
    text: str
    source: AnswerSource
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    passages: list[Passage] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def badge(self) -> str:
        return {"corpus": "Course materials", "model": "Model knowledge (not verified)", "web": "Web"}[self.source]
