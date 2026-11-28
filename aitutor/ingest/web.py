"""Fetch public-domain and openly licensed text: Project Gutenberg and Wikipedia."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import httpx

from ..types import Document, PageText
from .clean import clean_text, remove_toc

log = logging.getLogger(__name__)

USER_AGENT = os.environ.get(
    "AITUTOR_USER_AGENT", "aitutor-book/0.1 (+https://github.com/iskander-akhmetov/ai-tutor-book) httpx"
)
WIKI_API = "https://{lang}.wikipedia.org/w/api.php"
WIKI_LICENSE = "CC BY-SA 4.0"
GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
GUTENBERG_LICENSE = "Public domain in the USA (Project Gutenberg)"
WIKI_END_SECTIONS = (
    "See also", "Notes", "References", "Citations", "Sources", "Bibliography", "Further reading",
    "External links", "Footnotes", "Notes and references", "Primary sources", "Secondary sources",
)
_PG_START = re.compile(r"^\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG E-?BOOK.*$", re.I | re.M)
_PG_END = re.compile(
    r"^(?:\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG E-?BOOK.*|End of (?:the )?Project Gutenberg.*)$", re.I | re.M
)


def slugify(text: str) -> str:
    # keep letters of every script: an ASCII-only pattern turns every Cyrillic title into "" and chunk ids collide
    return re.sub(r"[\W_]+", "-", text.lower()).strip("-")


def http_get(url: str, *, params: dict | None = None, retries: int = 4, backoff: float = 2.0,
             timeout: float = 60.0, client: httpx.Client | None = None) -> httpx.Response:
    """GET with a descriptive User-Agent and exponential backoff on 429, 5xx and network errors."""
    own = client is None
    client = client or httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=timeout)
    try:
        for attempt in range(retries + 1):
            try:
                r = client.get(url, params=params)
                if r.status_code != 429 and r.status_code < 500:
                    r.raise_for_status()
                    return r
                wait = float(r.headers.get("Retry-After", backoff * 2 ** attempt))
            except httpx.TransportError as exc:
                wait = backoff * 2 ** attempt
                log.warning("GET %s failed (%s)", url, exc)
            if attempt == retries:
                raise RuntimeError(f"GET {url} failed after {retries + 1} attempts")
            time.sleep(min(wait, 60.0))
    finally:
        if own:
            client.close()
    raise AssertionError("unreachable")


def strip_gutenberg_boilerplate(text: str) -> str:
    """Keep only the book between the START and END markers, without the 'Produced by' credit."""
    text = text.replace("\r\n", "\n")
    start = _PG_START.search(text)
    begin = start.end() if start else 0
    end = _PG_END.search(text, begin)
    body = text[begin:end.start() if end else len(text)]
    body = re.sub(r"\A\s*(?:Produced by|This e-?book was produced by)[^\n]*(?:\n[^\n]+)*\n", "", body, flags=re.I)
    body = re.sub(r"(?<!\w)_([^_\n]+?)_(?!\w)", r"\1", body)
    return body.strip()


def _gutenberg_field(text: str, name: str) -> str | None:
    m = re.search(rf"^{name}:\s*(.+)$", text[:5000], re.M)
    return m.group(1).strip() if m else None


def fetch_gutenberg(book_id: int, *, cache_dir: str | Path | None = None, base_url: str = GUTENBERG_URL,
                    client: httpx.Client | None = None) -> Document:
    """Download a plain-text UTF-8 ebook, strip the Gutenberg header, footer and table of contents."""
    cached = Path(cache_dir) / f"gutenberg-{book_id}.txt" if cache_dir else None
    if cached and cached.exists():
        data = cached.read_bytes()
        retrieved = datetime.fromtimestamp(cached.stat().st_mtime, timezone.utc)
    else:
        data = http_get(base_url.format(id=book_id), client=client).content
        retrieved = datetime.now(timezone.utc)
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(data)
    raw = data.decode("utf-8-sig", errors="replace")
    text = clean_text(remove_toc(strip_gutenberg_boilerplate(raw)))
    return Document(
        id=f"gutenberg-{book_id}",
        title=_gutenberg_field(raw, "Title") or f"Project Gutenberg #{book_id}",
        pages=[PageText(page=1, text=text)],
        url=f"https://www.gutenberg.org/ebooks/{book_id}",
        lang="en",
        license=GUTENBERG_LICENSE,
        meta={"paginated": False, "author": _gutenberg_field(raw, "Author"),
              "retrieved": retrieved.isoformat(timespec="seconds"), "gutenberg_id": book_id},
    )


def strip_wikipedia_tail(text: str) -> str:
    """Cut the trailing run of reference-type sections (See also, Notes, References, ...).

    Only the final run counts: articles on emperors often open with a
    ``Sources`` section about the ancient sources, which is real content.
    """
    end_names = {s.lower() for s in WIKI_END_SECTIONS}
    cut = None
    for m in re.finditer(r"^==\s*([^=\n]+?)\s*==\s*$", text, re.M):
        if m.group(1).lower() in end_names:
            cut = m.start() if cut is None else cut
        else:
            cut = None
    return text[:cut].rstrip() if cut is not None else text


def fetch_wikipedia(title: str, lang: str = "en", *, cache_dir: str | Path | None = None,
                    client: httpx.Client | None = None) -> Document:
    """Fetch an article as plain text through the MediaWiki API (TextExtracts), with its revision ID."""
    cached = Path(cache_dir) / f"wikipedia-{lang}-{slugify(title)}.json" if cache_dir else None
    if cached and cached.exists():
        page = json.loads(cached.read_text(encoding="utf-8"))
    else:
        params = {
            "action": "query", "format": "json", "formatversion": "2", "redirects": "1",
            "prop": "extracts|info|revisions", "explaintext": "1", "exsectionformat": "wiki",
            "inprop": "url", "rvprop": "ids|timestamp", "titles": title,
        }
        page = http_get(WIKI_API.format(lang=lang), params=params, client=client).json()["query"]["pages"][0]
        if page.get("missing") or "extract" not in page:
            raise ValueError(f"Wikipedia ({lang}) has no article titled {title!r}")
        page["retrieved"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if cached:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
    revision = page["revisions"][0]["revid"] if page.get("revisions") else page.get("lastrevid")
    url = page.get("canonicalurl") or f"https://{lang}.wikipedia.org/wiki/{quote(page['title'].replace(' ', '_'))}"
    return Document(
        id=f"wiki-{lang}-{slugify(page['title'])}",
        title=f"Wikipedia: {page['title']}",
        pages=[PageText(page=1, text=clean_text(strip_wikipedia_tail(page["extract"])))],
        url=url,
        lang=lang,
        license=WIKI_LICENSE,
        meta={"paginated": False, "revision_id": revision, "retrieved": page.get("retrieved"),
              "permalink": f"https://{lang}.wikipedia.org/w/index.php?oldid={revision}"},
    )
