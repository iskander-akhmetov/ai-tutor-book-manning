"""Run the tutor service: ``python -m aitutor.serve``. All configuration comes from environment variables."""
from __future__ import annotations

import logging
import os


def _csv(name: str) -> list[str]:
    return [v.strip() for v in os.environ.get(name, "").split(",") if v.strip()]


def main() -> None:
    import uvicorn

    from ..config import get_settings
    from ..pipeline import Tutor
    from .app import create_app

    logging.basicConfig(level=os.environ.get("AITUTOR_LOG_LEVEL", "INFO"))
    settings = get_settings()
    chunks = os.environ.get("AITUTOR_CHUNKS", str(settings.data_dir / "chunks_rome_en.jsonl"))
    offline = os.environ.get("AITUTOR_OFFLINE", "0") == "1"
    tutor = Tutor.from_chunks_file(chunks, offline=offline)

    event_logger = None
    try:
        from ..monitor.events import EventLogger

        settings.log_dir.mkdir(parents=True, exist_ok=True)
        event_logger = EventLogger(settings.log_dir / "events.jsonl")
    except ImportError:
        logging.getLogger("aitutor.serve").info("aitutor.monitor not available; event log disabled")

    app = create_app(
        tutor,
        api_tokens=set(_csv("AITUTOR_API_TOKENS")) or None,
        rate_limit_per_min=int(os.environ.get("AITUTOR_RATE_LIMIT_PER_MIN", "30")),
        cors_origins=_csv("AITUTOR_CORS_ORIGINS") or None,
        settings=settings,
        event_logger=event_logger,
    )
    uvicorn.run(app, host=os.environ.get("AITUTOR_HOST", "0.0.0.0"),
                port=int(os.environ.get("PORT", os.environ.get("AITUTOR_PORT", "8000"))),
                proxy_headers=True, log_level="info")


if __name__ == "__main__":
    main()
