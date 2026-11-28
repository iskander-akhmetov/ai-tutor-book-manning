"""Ingestion: PDFs, plain text and web pages become chunks with provenance."""
from __future__ import annotations

import json
import logging
from pathlib import Path

from ..types import Chunk, Document, PageText
from .chunk import chunk_document, split_sentences
from .clean import clean_text, dehyphenate, remove_toc, strip_headers_footers
from .pdf import extract_pdf, page_labels, scanned_pages
from .store import build_manifest, load_chunks, save_chunks, write_manifest
from .web import fetch_gutenberg, fetch_wikipedia, slugify, strip_gutenberg_boilerplate

log = logging.getLogger(__name__)

__all__ = [
    "build_manifest", "chunk_document", "clean_text", "dehyphenate", "extract_pdf", "fetch_gutenberg",
    "fetch_wikipedia", "ingest_folder", "load_chunks", "load_document", "remove_toc", "save_chunks",
    "split_sentences", "strip_headers_footers", "write_manifest",
]


def _sidecar(path: Path) -> dict:
    meta_file = path.with_suffix(".meta.json")
    return json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}


def load_document(path: str | Path) -> Document:
    """Read one PDF or .txt file into a cleaned Document.

    Title, license, URL and language come from an optional sidecar file
    ``<name>.meta.json``; without it the license is recorded as ``unknown``.
    """
    path = Path(path)
    info = _sidecar(path)
    meta: dict = {}
    if path.suffix.lower() == ".pdf":
        raw = extract_pdf(path)
        empty = scanned_pages(raw)
        if empty:
            log.warning("%s: %d of %d pages have no text layer (OCR needed): %s",
                        path.name, len(empty), len(raw), empty[:10])
        pages = [PageText(p.page, clean_text(p.text, footnote_markers=True)) for p in strip_headers_footers(raw)]
        meta.update(empty_pages=empty, page_labels=page_labels(path))
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        if "PROJECT GUTENBERG" in text[:20000].upper():
            text = remove_toc(strip_gutenberg_boilerplate(text))
        parts = text.split("\f")
        meta["paginated"] = len(parts) > 1
        pages = [PageText(i, clean_text(t)) for i, t in enumerate(parts, start=1)]
    if not info.get("license"):
        log.warning("%s: no license recorded; add %s", path.name, path.with_suffix(".meta.json").name)
    return Document(
        id=info.get("id") or slugify(path.stem),
        title=info.get("title") or path.stem,
        pages=pages,
        source_path=str(path),
        url=info.get("url"),
        lang=info.get("lang", "en"),
        license=info.get("license", "unknown"),
        meta=meta,
    )


def ingest_folder(folder: str | Path, out_path: str | Path, *, manifest_path: str | Path | None = None,
                  **chunk_kwargs) -> list[Chunk]:
    """Extract, clean and chunk every PDF and .txt file in ``folder``; save the chunks as JSONL."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".pdf", ".txt"))
    docs = [load_document(p) for p in files]
    chunks = [c for d in docs for c in chunk_document(d, **chunk_kwargs)]
    save_chunks(chunks, out_path)
    if manifest_path:
        write_manifest(build_manifest(docs, chunks, out_path), manifest_path)
    log.info("ingested %d files into %d chunks -> %s", len(docs), len(chunks), out_path)
    return chunks
