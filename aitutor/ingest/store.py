"""JSONL chunk storage and the corpus manifest."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from ..types import Chunk, Document


def save_chunks(chunks: list[Chunk], path: str | Path) -> None:
    """Write one JSON object per line, UTF-8, non-ASCII kept readable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: str | Path) -> list[Chunk]:
    with Path(path).open(encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def build_manifest(docs: list[Document], chunks: list[Chunk], chunks_path: str | Path | None = None) -> dict:
    """Describe every document (title, URL, license, size) and the chunk file it produced."""
    per_doc = Counter(c.doc_id for c in chunks)
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_documents": len(docs),
        "n_chunks": len(chunks),
        "n_words": sum(len(c.text.split()) for c in chunks),
        "documents": [
            {
                "id": d.id, "title": d.title, "url": d.url, "source_path": d.source_path,
                "license": d.license, "lang": d.lang, "n_chunks": per_doc[d.id],
                "n_words": sum(len(p.text.split()) for p in d.pages),
                **{k: v for k, v in d.meta.items() if k in ("author", "revision_id", "retrieved", "permalink")},
            }
            for d in docs
        ],
    }
    if chunks_path is not None and Path(chunks_path).exists():
        manifest["chunks_file"] = Path(chunks_path).name
        manifest["chunks_sha256"] = file_sha256(chunks_path)
    return manifest


def write_manifest(manifest: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
