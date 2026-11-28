"""Web search behind a small protocol, so a web answer can cite only URLs that were actually retrieved."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from urllib.parse import quote, urlparse

import httpx

USER_AGENT = "aitutor-book/0.1 (https://github.com/iskander-akhmetov/ai-tutor-book)"


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str


class WebSearch(Protocol):
    def search(self, query: str, k: int = 5) -> list[WebResult]: ...


class WikipediaSearch:
    """Search Wikipedia through the MediaWiki Action API (no key needed).

    One request runs the full-text search and returns the plain-text lead
    section of each hit, which makes a far better snippet than the HTML
    fragment of ``list=search``.
    """

    def __init__(self, lang: str = "en", *, timeout: float = 15.0, max_chars: int = 1200,
                 client: httpx.Client | None = None):
        self.lang = lang
        self.endpoint = f"https://{lang}.wikipedia.org/w/api.php"
        self.max_chars = max_chars
        self._http = client or httpx.Client(timeout=timeout, headers={"User-Agent": USER_AGENT})

    def search(self, query: str, k: int = 5) -> list[WebResult]:
        params = {
            "action": "query", "format": "json", "formatversion": 2,
            "generator": "search", "gsrsearch": query, "gsrlimit": min(k, 20),
            "prop": "extracts|info", "exintro": 1, "explaintext": 1, "exlimit": "max",
            "inprop": "url",
        }
        r = self._http.get(self.endpoint, params=params)
        r.raise_for_status()
        pages = sorted(r.json().get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
        return [
            WebResult(
                title=p["title"],
                url=p.get("fullurl") or f"https://{self.lang}.wikipedia.org/wiki/{quote(p['title'].replace(' ', '_'))}",
                snippet=_shorten(p.get("extract", ""), self.max_chars),
            )
            for p in pages[:k]
        ]


class FakeWebSearch:
    """Returns the results it was given; records every query for assertions."""

    def __init__(self, results: list[WebResult] | None = None):
        self.results = list(results or [])
        self.queries: list[str] = []

    def search(self, query: str, k: int = 5) -> list[WebResult]:
        self.queries.append(query)
        return self.results[:k]


def domain_of(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def filter_allowed(results: list[WebResult], allow_domains: list[str]) -> list[WebResult]:
    """Keep results whose host is an allowed domain or a subdomain of one; empty list = allow all."""
    if not allow_domains:
        return list(results)
    allowed = [d.lower().strip().removeprefix("www.") for d in allow_domains if d.strip()]
    kept = []
    for r in results:
        host = domain_of(r.url)
        if any(host == d or host.endswith("." + d) for d in allowed):
            kept.append(r)
    return kept


def _shorten(text: str, max_chars: int) -> str:
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    return cut[: cut.rfind(" ")] + " ..." if " " in cut else cut
