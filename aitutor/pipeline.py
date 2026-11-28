"""The ``Tutor`` facade that wires every chapter's component into one object."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import Settings, get_settings
from .llm import FakeLLM, LLMClient
from .types import Answer, Chunk, Passage

if TYPE_CHECKING:
    from .cache import ExactCache
    from .retrieve.base import Retriever
    from .tutor.grader import Grade
    from .tutor.memory import LearnerStore
    from .tutor.quiz import QuizItem
    from .web_search import WebSearch


@dataclass
class TutorConfig:
    k_retrieve: int = 30
    k_rerank: int = 8
    compress_ratio: float = 0.25
    max_context_words: int = 400
    use_reranker: bool = True
    use_centrality: bool = False


class Tutor:
    def __init__(
        self,
        chunks: list[Chunk],
        llm: LLMClient,
        retriever: "Retriever",
        *,
        reranker: Any = None,
        web: "WebSearch | None" = None,
        store: "LearnerStore | None" = None,
        cache: "ExactCache | None" = None,
        config: TutorConfig | None = None,
        settings: Settings | None = None,
        corpus_version: str = "v1",
    ):
        from .generate import GroundedGenerator

        self.chunks = chunks
        self.chunks_by_id = {c.id: c for c in chunks}
        self._llm = llm
        self.retriever = retriever
        self.reranker = reranker
        self.web = web
        self.store = store
        self.cache = cache
        self.config = config or TutorConfig()
        self._settings = settings or get_settings()
        self.corpus_version = corpus_version
        self.generator = GroundedGenerator(llm, settings=self._settings)
        self._items: dict[str, "QuizItem"] = {}
        self._centrality: dict[str, float] | None = None

    @property
    def llm(self) -> LLMClient:
        return self._llm

    @llm.setter
    def llm(self, value: LLMClient) -> None:
        self._llm = value
        if hasattr(self, "generator"):
            self.generator.llm = value

    @property
    def settings(self) -> Settings:
        return self._settings

    @settings.setter
    def settings(self, value: Settings) -> None:
        self._settings = value
        if hasattr(self, "generator"):
            self.generator.settings = value

    @classmethod
    def from_chunks_file(cls, path: str | Path, llm: LLMClient | None = None, *, offline: bool = False) -> "Tutor":
        from .ingest.store import load_chunks
        from .monitor.events import corpus_fingerprint
        from .retrieve.bm25 import BM25Retriever
        from .retrieve.dense import DenseRetriever, Embedder, HashingEmbedder
        from .retrieve.hybrid import HybridRetriever
        from .retrieve.rerank import CrossEncoderReranker, LexicalOverlapReranker
        from .tutor.memory import LearnerStore
        from .web_search import FakeWebSearch, WikipediaSearch

        chunks = load_chunks(path)
        embedder = HashingEmbedder() if offline else Embedder()
        retriever = HybridRetriever([BM25Retriever(chunks), DenseRetriever(chunks, embedder=embedder)])
        reranker = LexicalOverlapReranker() if offline else CrossEncoderReranker()
        if llm is None:
            from .llm import get_client

            llm = FakeLLM() if offline else get_client()
        web = FakeWebSearch() if offline else WikipediaSearch()
        store = LearnerStore(":memory:")
        return cls(chunks, llm, retriever, reranker=reranker, web=web, store=store,
                   corpus_version=corpus_fingerprint(chunks))

    def fallbacks(self) -> list[str]:
        """Sources the teacher allows after an abstention, in button order."""
        return [
            name
            for name, allowed in (("model", self.settings.allow_model_fallback), ("web", self.settings.allow_web_fallback))
            if allowed
        ]

    def retrieve(self, question: str) -> list[Passage]:
        passages = self.retriever.search(question, k=self.config.k_retrieve)
        if self.reranker is not None and self.config.use_reranker:
            passages = self.reranker.rerank(question, passages, top_k=self.config.k_rerank)
        else:
            passages = passages[: self.config.k_rerank]
        if self.config.use_centrality and passages:
            from .retrieve.centrality import boost_with_centrality, centrality_scores
            from .retrieve.dense import HashingEmbedder

            if self._centrality is None:
                vecs = HashingEmbedder().encode_passages([c.text for c in self.chunks])
                self._centrality = centrality_scores(vecs, [c.id for c in self.chunks])
            passages = boost_with_centrality(passages, self._centrality)
        return passages

    def ask(
        self,
        question: str,
        *,
        source: str = "corpus",
        level: str = "intermediate",
        mode: str = "explain",
        session_id: str | None = None,
        learner_id: str | None = None,
    ) -> Answer:
        t0 = time.perf_counter()
        key = None
        if self.cache is not None:
            key = self.cache.key(question, source, level, self.corpus_version, mode=mode)
            hit = self.cache.get(key)
            if hit is not None:
                hit.meta["cache"] = "hit"
                hit.meta["cache_hit"] = True
                return hit

        if source not in ("corpus", "model", "web"):
            raise ValueError(f"unknown source {source!r}; use 'corpus', 'model' or 'web'")
        if source != "corpus" and source not in self.fallbacks():
            return Answer(
                text="Your teacher has turned this option off for this course.",
                source=source,  # type: ignore[arg-type]
                abstained=True,
                latency_ms=(time.perf_counter() - t0) * 1000,
                meta={"reason": "disabled_by_teacher", "fallbacks": self.fallbacks()},
            )
        try:
            if source == "corpus":
                answer = self._ask_corpus(question, level=level, mode=mode)
            elif source == "model":
                answer = self.generator.answer_from_model(question, level=level)
            else:
                from .web_search import WikipediaSearch

                web = self.web or WikipediaSearch()
                answer = self.generator.answer_from_web(
                    question, web, level=level, allow_domains=self.settings.web_allow_domains or None
                )
        except Exception as exc:  # network, model server or parsing failure: report it, never cache it
            answer = Answer(
                text="The tutor could not answer right now. Please try again in a moment.",
                source=source,  # type: ignore[arg-type]
                abstained=True,
                meta={"error": f"{type(exc).__name__}: {exc}"},
            )

        answer.latency_ms = (time.perf_counter() - t0) * 1000
        answer.meta.update({"mode": mode, "session_id": session_id})
        if answer.abstained and source == "corpus":
            answer.meta["fallbacks"] = self.fallbacks()
        if self.store is not None and (learner_id or session_id):
            lid = learner_id or session_id
            assert lid is not None
            self.store.record_interaction(lid, topic=question[:80], question=question, source=answer.source)
        if self.cache is not None and key is not None and not answer.abstained and "error" not in answer.meta:
            self.cache.set(key, answer)
        return answer

    def _ask_corpus(self, question: str, *, level: str, mode: str) -> Answer:
        from .compress import hierarchical_compress
        from .serve.safety import sanitize_passage

        passages = self.retrieve(question)
        context = hierarchical_compress(
            passages, question, ratio=self.config.compress_ratio, max_words=self.config.max_context_words
        )
        # documents are untrusted input: neutralise instructions hidden in them before the model sees them
        context.sentences = [(sanitize_passage(s), cid) for s, cid in context.sentences]
        answer = self.generator.answer(question, context, self.chunks_by_id, level=level, mode=mode)
        answer.passages = passages
        # the judge must see the numbered sentences the markers refer to, not the raw passages
        answer.meta["context"] = context.render(self.chunks_by_id) if context.sentences else ""
        return answer

    def quiz(self, topic: str, n: int = 5) -> list["QuizItem"]:
        from .tutor.quiz import generate_quiz

        items = generate_quiz(self.retrieve(topic), self.llm, n=n)
        self._items.update({it.id: it for it in items})
        return items

    def get_item(self, item_id: str) -> "QuizItem | None":
        return self._items.get(item_id)

    def grade(self, item: "QuizItem", learner_answer: str, *, learner_id: str | None = None,
              topic: str | None = None) -> "Grade":
        from .tutor.grader import grade_answer, grade_mcq

        if item.kind == "mcq":
            result = grade_mcq(item, learner_answer)
        else:
            result = grade_answer(item, learner_answer, self.llm)
        if self.store is not None and learner_id:
            norm_score = result.score / result.max_score if result.max_score else 0.0
            self.store.record_quiz(learner_id, item.id, topic or item.question[:60], norm_score)
        return result

    def profile(self, learner_id: str) -> dict[str, Any]:
        if self.store is None:
            return {
                "learner_id": learner_id,
                "level": "intermediate",
                "lang": "en",
                "topics_covered": [],
                "quizzes_taken": 0,
                "mean_quiz_score": None,
                "mastery": {},
                "reviews_due": 0,
                "due_items": [],
            }
        prof = self.store.get_profile(learner_id)
        if not prof:
            self.store.upsert_learner(learner_id)
            prof = self.store.get_profile(learner_id)
        cards = self.store.due_reviews(learner_id)
        prof["due_items"] = [
            {"item_id": c.item_id, "interval_days": c.interval_days, "easiness": c.easiness,
             "due": c.due.isoformat(timespec="seconds")}
            for c in cards
        ]
        return prof
