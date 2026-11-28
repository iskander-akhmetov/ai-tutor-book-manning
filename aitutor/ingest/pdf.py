"""Page-by-page text extraction from PDF files."""
from __future__ import annotations

import logging
from pathlib import Path

from ..types import PageText

log = logging.getLogger(__name__)


def extract_pdf(path: str | Path, *, engine: str = "pypdf") -> list[PageText]:
    """Return the text of every page, numbered from 1 as in the PDF viewer.

    ``engine="pymupdf"`` uses PyMuPDF (if installed), which sorts text blocks
    by position and usually handles two-column layouts better than pypdf.
    A page that fails to extract becomes an empty page instead of an exception.
    """
    path = Path(path)
    if engine == "pymupdf":
        import fitz

        with fitz.open(path) as doc:
            return [PageText(page=i, text=p.get_text("text", sort=True)) for i, p in enumerate(doc, start=1)]
    if engine != "pypdf":
        raise ValueError(f"unknown engine {engine!r}")

    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:  # malformed content streams are common in the wild
            log.warning("%s: page %d failed to extract (%s)", path.name, i, exc)
            text = ""
        pages.append(PageText(page=i, text=text))
    return pages


def page_labels(path: str | Path) -> list[str]:
    """Printed page labels (``"xii"``, ``"1"``, ...), which often differ from PDF page indices."""
    from pypdf import PdfReader

    try:
        return list(PdfReader(Path(path)).page_labels)
    except Exception:
        return []


def scanned_pages(pages: list[PageText], min_chars: int = 25) -> list[int]:
    """Pages with almost no extractable text: probably scanned images that need OCR."""
    return [p.page for p in pages if len(p.text.strip()) < min_chars]
