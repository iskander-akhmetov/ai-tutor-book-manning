# Build an AI Tutor — companion code (Manning 11-chapter edition)

Code for the book *Build an AI Tutor: Turn Your Documents into a Grounded, Production-Ready LLM Learning Assistant* by Iskander Akhmetov.

You start with a folder of documents about one subject and finish with a deployed tutor that:

- runs in the browser from Chapter 1, answering with citations to source and page and saying plainly when its documents do not cover a question;
- offers **Answer from model knowledge** and **Search the web** only when the learner presses those buttons, and labels every answer with its source badge;
- explains at the learner's level, gives hints on a 3-rung hint ladder instead of handing out answers, and asks Socratic questions back;
- generates and grades grounded quizzes, remembers what the learner knows in SQLite, and schedules spaced-repetition reviews (SM-2 and FSRS);
- is evaluated in CI, benchmarked across models by a disciplined selection method, cached and costed, served with FastAPI and local open-weight voice input/output (Whisper ASR + Piper TTS), monitored for drift, and ported to English, Russian and Kazakh.

The book grew out of the author's course *Building Intelligent AI Tutors for Domain-Specific Knowledge* (SDU University Winter School 2025), also available on Udemy:
https://www.udemy.com/course/building-intelligent-ai-tutors-for-domain-specific-knowledge/

## Quick start

```bash
git clone https://github.com/iskander-akhmetov/ai-tutor-book-manning
cd ai-tutor-book-manning
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .     # or: pip install -e ".[all]"
pytest -m "not models"                                   # offline tests, no models needed
python scripts/download_corpus.py                        # Gibbon + Wikipedia -> data/chunks_rome_en.jsonl
```

Run a local model with [Ollama](https://ollama.com) (any OpenAI-compatible endpoint works):

```bash
ollama pull gemma3:4b
export AITUTOR_LLM_BASE_URL=http://localhost:11434/v1
export AITUTOR_LLM_MODEL=gemma3:4b
python -m aitutor.serve                                  # http://localhost:8000
```

## Layout (11 Chapters in 3 Parts + 4 Appendices)

| Path | What it is | Chapter / Appendix |
|---|---|---|
| `aitutor/types.py`, `config.py`, `llm.py` | Shared types, settings, one OpenAI-compatible LLM client, `FakeLLM` | Ch 1, App A |
| `aitutor/ingest/` | PDF, Gutenberg and Wikipedia ingestion, cleaning, chunking with provenance | Ch 2, App B |
| `aitutor/retrieve/bm25.py`, `dense.py`, `hybrid.py`, `metrics.py` | BM25, dense, hybrid (RRF), retrieval evaluation | Ch 2 |
| `aitutor/retrieve/rerank.py`, `aitutor/compress.py` | Cross-encoder reranking, question routing, hierarchical extractive compression | Ch 3 |
| `aitutor/generate.py`, `web_search.py` | Grounded answers with citations, abstention, model and web fallbacks | Ch 4 |
| `aitutor/tutor/modes.py` | Tutoring modes (`explain`, `hint`, `socratic`, `check`) and state machine | Ch 5 |
| `aitutor/tutor/quiz.py`, `grader.py`, `aitutor/retrieve/entities.py` | Entity & timeline index, grounded quiz generation, rubric grading | Ch 6 |
| `aitutor/tutor/memory.py`, `fsrs.py`, `tools.py` | Conversation memory, learner profile, SM-2 & FSRS spaced repetition, tools | Ch 7 |
| `aitutor/eval/` | Evaluation suite and cross-family LLM judge | Ch 8 |
| `aitutor/bench.py`, `cache.py`, `cost.py` | Model selection method & harness, exact and semantic caches, cost tracking | Ch 9 |
| `aitutor/serve/` (`app.py`, `safety.py`, `voice.py`, `lti.py`, `static/index.html`) | FastAPI service, SSE streaming, progressive web client (v1–v6), safety, Whisper ASR & Piper TTS, LTI 1.3 | Ch 1, 4–7, 10 |
| `aitutor/monitor/` | Event logging, weekly reports, Jensen–Shannon drift, failure triage | Ch 11 |
| `aitutor/multilingual/` | Language detection, Russian and Kazakh stemming, token cost, cross-lingual answers | App D |
| `notebooks/ch01_*.ipynb` .. `ch11_*.ipynb`, `appD_*.ipynb`, `extra_*.ipynb` | Chapter notebooks + Appendix D & GraphRAG/PageRank bonus notebooks | Ch 1–11, App D |
