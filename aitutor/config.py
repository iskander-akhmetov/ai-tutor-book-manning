"""Settings read from environment variables (or a .env file loaded by the caller)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    llm_base_url: str = field(default_factory=lambda: _env("AITUTOR_LLM_BASE_URL", "http://localhost:11434/v1"))
    llm_model: str = field(default_factory=lambda: _env("AITUTOR_LLM_MODEL", "gemma3:4b"))
    llm_api_key: str = field(default_factory=lambda: _env("AITUTOR_LLM_API_KEY", "ollama"))
    llm_reasoning_effort: str = field(default_factory=lambda: _env("AITUTOR_LLM_REASONING_EFFORT", ""))
    embed_model: str = field(default_factory=lambda: _env("AITUTOR_EMBED_MODEL", "intfloat/multilingual-e5-small"))
    rerank_model: str = field(default_factory=lambda: _env("AITUTOR_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"))
    data_dir: Path = field(default_factory=lambda: Path(_env("AITUTOR_DATA_DIR", "data")))
    index_dir: Path = field(default_factory=lambda: Path(_env("AITUTOR_INDEX_DIR", "data/index")))
    log_dir: Path = field(default_factory=lambda: Path(_env("AITUTOR_LOG_DIR", "logs")))
    allow_model_fallback: bool = field(default_factory=lambda: _env("AITUTOR_ALLOW_MODEL_FALLBACK", "1") == "1")
    allow_web_fallback: bool = field(default_factory=lambda: _env("AITUTOR_ALLOW_WEB_FALLBACK", "1") == "1")
    web_allow_domains: list[str] = field(
        default_factory=lambda: [d for d in _env("AITUTOR_WEB_ALLOW_DOMAINS", "").split(",") if d]
    )


def get_settings() -> Settings:
    return Settings()
