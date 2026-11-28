"""Lexical retrieval with Okapi BM25."""
from __future__ import annotations

from typing import Callable

from rank_bm25 import BM25Okapi

from ..types import Chunk, Passage
from .base import ranked, tokenize


class BM25Retriever:
    """BM25 over chunk text; ``k1`` controls term-frequency saturation, ``b`` length normalisation."""

    name = "bm25"

    def __init__(
        self,
        chunks: list[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = tokenize,
    ):
        if not chunks:
            raise ValueError("BM25Retriever needs at least one chunk")
        self.chunks = chunks
        self.tokenizer = tokenizer
        corpus = [tokenizer(self._indexed_text(c)) or ["<empty>"] for c in chunks]
        self._bm25 = BM25Okapi(corpus, k1=k1, b=b, epsilon=0.25)

    @staticmethod
    def _indexed_text(chunk: Chunk) -> str:
        return f"{chunk.section or ''} {chunk.text}"

    def scores(self, query: str):
        return self._bm25.get_scores(self.tokenizer(query))

    def search(self, query: str, k: int = 10) -> list[Passage]:
        if not self.tokenizer(query):
            return []
        scores = self.scores(query)
        hits = [p for p in ranked(self.chunks, scores, k, self.name) if p.score > 0]
        for r, p in enumerate(hits, 1):
            p.rank = r
        return hits
