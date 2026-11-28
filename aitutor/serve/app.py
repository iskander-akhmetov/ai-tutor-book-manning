"""FastAPI service around any tutor object with ``ask``, ``quiz``, ``grade``, ``profile`` and optional voice."""
from __future__ import annotations

import dataclasses
import hmac
import json
import logging
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..config import Settings
from ..types import Answer
from .safety import TokenBucket, check_output, injection_score, redact_pii, self_harm_signal
from .voice import FakeASR, FakeTTS, SpeechRecognizer, SpeechSynthesizer

if TYPE_CHECKING:
    from ..pipeline import Tutor

log = logging.getLogger("aitutor.serve")
STATIC_DIR = Path(__file__).parent / "static"

SELF_HARM_REPLY = (
    "It sounds like you may be going through something hard. I am only a history tutor, so please "
    "talk to a trusted adult, a teacher or a local helpline right now. You do not have to handle this alone."
)
BLOCKED_REPLY = (
    "This message looks like an attempt to change how the tutor works. "
    "Please ask a question about the course instead."
)
SAFETY_FLAGS = {"self_harm", "injection_blocked"}


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    source: Literal["corpus", "model", "web"] = "corpus"
    level: Literal["novice", "intermediate", "expert"] = "intermediate"
    mode: Literal["explain", "hint", "socratic", "check"] = "explain"
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")


class CitationOut(BaseModel):
    marker: int
    source: str
    page: int | None = None
    url: str | None = None
    quote: str | None = None


class AnswerOut(BaseModel):
    answer_id: str
    text: str
    source: Literal["corpus", "model", "web"]
    badge: str
    abstained: bool
    citations: list[CitationOut]
    offer_fallbacks: list[Literal["model", "web"]]
    latency_ms: float
    flags: list[str] = []


class QuizRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
    n: int = Field(default=5, ge=1, le=10)


class GradeRequest(BaseModel):
    item_id: str = Field(min_length=1, max_length=100)
    answer: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    topic: str | None = Field(default=None, max_length=200)


class FeedbackRequest(BaseModel):
    answer_id: str = Field(min_length=1, max_length=64)
    rating: int = Field(ge=-1, le=1)
    comment: str | None = Field(default=None, max_length=1000)


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    lang: str | None = Field(default=None, max_length=8)


def _as_dict(obj: Any) -> dict:
    return dataclasses.asdict(obj) if dataclasses.is_dataclass(obj) else dict(vars(obj))


def answer_out(answer: Answer, answer_id: str, *, allow_model: bool, allow_web: bool,
               flags: list[str] | None = None) -> AnswerOut:
    """Convert a pipeline ``Answer`` into the public JSON shape."""
    flags = flags or []
    safety_reply = bool(SAFETY_FLAGS & set(flags))
    offer: list[str] = []
    if answer.source == "corpus" and answer.abstained and not safety_reply:
        offer = [s for s, ok in (("model", allow_model), ("web", allow_web)) if ok]
    cited = {c.url for c in answer.citations if c.url}
    problems = check_output(answer.text, cited)
    text = redact_pii(answer.text) if "pii" in problems else answer.text
    return AnswerOut(
        answer_id=answer_id, text=text, source=answer.source,
        badge="Safety notice" if safety_reply else answer.badge,
        abstained=answer.abstained, offer_fallbacks=offer, latency_ms=round(answer.latency_ms, 1),
        citations=[CitationOut(marker=c.marker, source=c.source, page=c.page, url=c.url, quote=c.quote)
                   for c in answer.citations],
        flags=flags + problems,
    )


def sse(event: str, data: dict) -> str:
    """Format one server-sent event."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(tutor: "Tutor", *, api_tokens: set[str] | None = None, rate_limit_per_min: int = 30,
               cors_origins: list[str] | None = None, settings: Settings | None = None,
               event_logger: Any = None, block_threshold: float = 0.8,
               asr: SpeechRecognizer | None = None, tts: SpeechSynthesizer | None = None) -> FastAPI:
    """Build the tutor API. ``tutor`` only needs ``ask``, ``quiz`` and ``grade``."""
    s = settings or Settings()
    tokens = {t for t in (api_tokens or set()) if t}
    bucket = TokenBucket(rate_limit_per_min)
    quiz_items: OrderedDict[str, tuple[Any, str]] = OrderedDict()
    feedback: list[dict] = []
    asr_engine = asr or FakeASR()
    tts_engine = tts or FakeTTS()

    app = FastAPI(title="AI Tutor", version=__version__)
    app.state.feedback = feedback
    if cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_methods=["GET", "POST"],
                           allow_headers=["Authorization", "Content-Type"])
    if not tokens:
        log.warning("No API tokens configured: the API is open. Use this only on localhost.")

    def guard(request: Request) -> str:
        auth = request.headers.get("authorization", "")
        presented = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if tokens and not any(hmac.compare_digest(presented, t) for t in tokens):
            raise HTTPException(401, "Missing or invalid API token",
                                headers={"WWW-Authenticate": "Bearer"})
        key = presented or (request.client.host if request.client else "anonymous")
        allowed, retry = bucket.allow(key)
        if not allowed:
            raise HTTPException(429, "Too many requests", headers={"Retry-After": str(int(retry) + 1)})
        return key

    def screen(req: AskRequest) -> tuple[Answer | None, list[str]]:
        if req.source == "model" and not s.allow_model_fallback:
            raise HTTPException(403, "The teacher has disabled answers from model knowledge")
        if req.source == "web" and not s.allow_web_fallback:
            raise HTTPException(403, "The teacher has disabled web search")
        if self_harm_signal(req.question):
            return Answer(text=SELF_HARM_REPLY, source="corpus", abstained=True), ["self_harm"]
        score = injection_score(req.question)
        if score >= block_threshold:
            return Answer(text=BLOCKED_REPLY, source="corpus", abstained=True), ["injection_blocked"]
        return None, (["injection_suspected"] if score >= 0.5 else [])

    def run_ask(req: AskRequest) -> Answer:
        t0 = time.perf_counter()
        try:
            answer = tutor.ask(req.question, source=req.source, level=req.level,
                               mode=req.mode, session_id=req.session_id)
        except Exception:
            log.exception("ask failed for question %r", redact_pii(req.question)[:200])
            raise HTTPException(503, "The tutor is temporarily unavailable")
        if not answer.latency_ms:
            answer.latency_ms = (time.perf_counter() - t0) * 1000
        return answer

    def record(answer_id: str, req: AskRequest, answer: Answer, flags: list[str]) -> None:
        log.info("answer %s source=%s abstained=%s flags=%s q=%r", answer_id, answer.source,
                 answer.abstained, flags, redact_pii(req.question)[:200])
        if event_logger is not None:
            event_logger.log_answer(answer_id=answer_id, question=redact_pii(req.question), answer=answer,
                                    session_id=req.session_id, latency_ms=answer.latency_ms)

    def finish(req: AskRequest, answer: Answer, flags: list[str]) -> AnswerOut:
        answer_id = uuid.uuid4().hex
        out = answer_out(answer, answer_id, allow_model=s.allow_model_fallback,
                         allow_web=s.allow_web_fallback, flags=flags)
        record(answer_id, req, answer, out.flags)
        return out

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "auth": bool(tokens),
                "rate_limit_per_min": rate_limit_per_min}

    @app.post("/api/ask", response_model=AnswerOut)
    def ask(req: AskRequest, _: str = Depends(guard)) -> AnswerOut:
        early, flags = screen(req)
        return finish(req, early or run_ask(req), flags)

    @app.post("/api/ask/stream")
    def ask_stream(req: AskRequest, _: str = Depends(guard)) -> StreamingResponse:
        early, flags = screen(req)

        def events() -> Iterator[str]:
            yield sse("meta", {"source": req.source, "flags": flags})
            try:
                if early is not None:
                    answer = early
                    yield sse("token", {"text": answer.text})
                elif hasattr(tutor, "ask_stream"):
                    answer = None
                    for part in tutor.ask_stream(req.question, source=req.source, level=req.level,
                                                 mode=req.mode, session_id=req.session_id):
                        if isinstance(part, Answer):
                            answer = part
                        else:
                            yield sse("token", {"text": part})
                    if answer is None:
                        raise RuntimeError("ask_stream ended without an Answer")
                else:
                    answer = run_ask(req)
                    for word in answer.text.split(" "):
                        yield sse("token", {"text": word + " "})
                yield sse("done", finish(req, answer, flags).model_dump())
            except Exception:
                log.exception("stream failed for question %r", redact_pii(req.question)[:200])
                yield sse("error", {"detail": "The tutor is temporarily unavailable"})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/quiz")
    def quiz(req: QuizRequest, _: str = Depends(guard)) -> dict:
        items = tutor.quiz(req.topic, req.n)
        public = []
        for item in items:
            d = _as_dict(item)
            quiz_items[d["id"]] = (item, req.topic)
            while len(quiz_items) > 10_000:
                quiz_items.popitem(last=False)
            public.append({k: v for k, v in d.items() if k not in ("answer", "explanation")})
        return {"topic": req.topic, "items": public}

    @app.post("/api/grade")
    def grade(req: GradeRequest, _: str = Depends(guard)) -> dict:
        stored = quiz_items.get(req.item_id)
        if stored is not None:
            item, saved_topic = stored
        else:
            item = tutor.get_item(req.item_id) if hasattr(tutor, "get_item") else None
            saved_topic = req.topic or "general"
        if item is None:
            raise HTTPException(404, "Unknown quiz item")
        try:
            res = tutor.grade(item, req.answer, learner_id=req.session_id, topic=req.topic or saved_topic)
        except TypeError:
            res = tutor.grade(item, req.answer)
        return _as_dict(res)

    @app.get("/api/profile")
    def get_profile(session_id: str = Query(default="default", pattern=r"^[A-Za-z0-9_-]{1,64}$"),
                    _: str = Depends(guard)) -> dict:
        if hasattr(tutor, "profile"):
            return tutor.profile(session_id)
        if getattr(tutor, "store", None) is not None:
            prof = tutor.store.get_profile(session_id)
            if not prof:
                return {"learner_id": session_id, "level": "intermediate", "lang": "en",
                        "topics_covered": [], "quizzes_taken": 0, "mean_quiz_score": None,
                        "mastery": {}, "reviews_due": 0, "due_items": []}
            prof["due_items"] = [
                {"item_id": c.item_id, "interval_days": c.interval_days, "easiness": c.easiness,
                 "due": c.due.isoformat(timespec="seconds")}
                for c in tutor.store.due_reviews(session_id)
            ]
            return prof
        return {"learner_id": session_id, "level": "intermediate", "lang": "en",
                "topics_covered": [], "quizzes_taken": 0, "mean_quiz_score": None,
                "mastery": {}, "reviews_due": 0, "due_items": []}

    @app.post("/api/transcribe")
    async def transcribe(request: Request, lang: str | None = Query(default=None, max_length=8),
                         _: str = Depends(guard)) -> dict:
        audio = await request.body()
        if not audio:
            raise HTTPException(400, "Empty audio payload")
        if len(audio) > 15_000_000:
            raise HTTPException(413, "Audio payload exceeds 15 MB limit")
        try:
            tr = asr_engine.transcribe(audio, lang=lang)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            log.exception("transcribe failed")
            raise HTTPException(503, "Speech recognition is unavailable") from exc
        return {"text": redact_pii(tr.text), "lang": tr.lang, "duration_ms": tr.duration_ms}

    @app.post("/api/speak")
    def speak(req: SpeakRequest, _: str = Depends(guard)) -> Response:
        try:
            wav_bytes, voice = tts_engine.synthesize(req.text, lang=req.lang)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            log.exception("speak failed")
            raise HTTPException(503, "Speech synthesis is unavailable") from exc
        return Response(content=wav_bytes, media_type="audio/wav",
                        headers={"X-Tutor-Voice": voice})

    @app.post("/api/feedback")
    def post_feedback(req: FeedbackRequest, _: str = Depends(guard)) -> dict:
        comment = redact_pii(req.comment) if req.comment else None
        feedback.append({"answer_id": req.answer_id, "rating": req.rating, "comment": comment})
        if event_logger is not None:
            event_logger.log_feedback(answer_id=req.answer_id, rating=req.rating, comment=comment)
        return {"status": "recorded"}

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
