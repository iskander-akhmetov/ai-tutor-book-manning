"""Cleaning for extracted PDF pages and downloaded text.

Cleaning keeps line and paragraph breaks: the chunker needs them to find
headings and paragraph boundaries. Lines inside a paragraph are joined later.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

from ..types import PageText

_SUPERSCRIPT_DIGITS = re.compile("[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+")
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_HYPHEN_BREAK = re.compile(r"([A-Za-z\u00c0-\u024f]+)-[ \t]*\n[ \t]*([a-z\u00df-\u024f][\w\u00c0-\u024f]*)")
_FOOTNOTE_MARK = re.compile(r"(?<=[a-z.,;:!?\u2019\u201d)])\d{1,4}(?=\s|$)", re.M)
_ROMAN = r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
_PAGE_NUMBER = re.compile(rf"^(?:page\s+)?[-\u2013\u2014\s]*(?:\d{{1,4}}|{_ROMAN})[-\u2013\u2014\s]*$", re.I)
_WIKI_HEADING = re.compile(r"^(={2,6})\s*(.+?)\s*\1$")
_NUMBERED_HEADING = re.compile(rf"^(?:chapter|book|part|volume|vol\.)\s+(?:\d+|{_ROMAN})\b", re.I)
_SMALL_WORDS = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
_PUNCT_OK = set(".,;:!?'\"()[]-\u2013\u2014\u2018\u2019\u201c\u201d\u2026/&%$")


def dehyphenate(text: str) -> str:
    """Join words split across lines, keeping the hyphen when the corpus spells the word with one."""
    text = re.sub("\u00ad[ \t]*\n[ \t]*", "", text).replace("\u00ad", "")
    vocab = Counter(w.lower() for w in re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", text))

    def join(m: re.Match) -> str:
        left, right = m.group(1), m.group(2)
        if vocab[f"{left}-{right}".lower()] > vocab[(left + right).lower()]:
            return f"{left}-{right}"
        return left + right

    return _HYPHEN_BREAK.sub(join, text)


def _is_noise(line: str) -> bool:
    if len(line) < 4:
        return False
    good = sum(ch.isalnum() or ch.isspace() or ch in _PUNCT_OK for ch in line)
    return good / len(line) < 0.6


def clean_text(text: str, *, footnote_markers: bool = False) -> str:
    """Normalize Unicode, repair hyphenation and whitespace, and drop OCR garbage lines.

    ``footnote_markers=True`` also removes reference numbers glued to words
    (``city.66 As``), which PDF exports of annotated books are full of.
    """
    if footnote_markers:
        text = _SUPERSCRIPT_DIGITS.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    text = dehyphenate(text)
    if footnote_markers:
        text = _FOOTNOTE_MARK.sub("", text)
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        if not _is_noise(line):
            lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _signature(line: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.lower())).strip()


def strip_headers_footers(pages: list[PageText], min_repeat: float = 0.5, zone: int = 2,
                          max_words: int = 10) -> list[PageText]:
    """Remove running headers, footers and page numbers.

    A short line (at most ``max_words`` words) in the top or bottom ``zone``
    lines of a page is dropped when its digit-insensitive signature appears in
    that zone on at least ``min_repeat`` of the non-empty pages, or when it is
    just a page number.
    """
    def edge_indices(lines: list[str]) -> list[int]:
        idx = [i for i, line in enumerate(lines) if line.strip()]
        return sorted(set(idx[:zone] + idx[-zone:]))

    split = [p.text.splitlines() for p in pages]
    counts: Counter[str] = Counter()
    for lines in split:
        counts.update({_signature(lines[i]) for i in edge_indices(lines) if len(lines[i].split()) <= max_words})
    nonempty = sum(1 for lines in split if any(line.strip() for line in lines))
    repeated = {s for s, c in counts.items() if nonempty >= 3 and c / nonempty >= min_repeat}

    out = []
    for page, lines in zip(pages, split):
        edges = set(edge_indices(lines))
        kept = [
            line for i, line in enumerate(lines)
            if not (i in edges and (_signature(line) in repeated or _PAGE_NUMBER.match(line.strip())))
        ]
        out.append(PageText(page=page.page, text="\n".join(kept)))
    return out


def heading_level(text: str, *, line_only: bool = False) -> tuple[int, str] | None:
    """Return ``(level, title)`` if a paragraph (or a single line) looks like a heading.

    Recognizes MediaWiki ``== Title ==`` lines, numbered headings such as
    ``Chapter XV: ...`` and, for whole paragraphs, short title-case lines.
    """
    flat = " ".join(text.split())
    if not flat:
        return None
    m = _WIKI_HEADING.match(flat)
    if m:
        return len(m.group(1)) - 1, m.group(2)
    words = flat.split()
    if _NUMBERED_HEADING.match(flat) and len(words) <= (12 if line_only else 25):
        return 1, flat
    if line_only or flat[-1] in ",;:" or not flat[0].isupper() or re.search(r"[\d_]", flat):
        return None
    if flat.isupper() and len(words) <= 12:
        return 1, flat
    if len(words) > 8:
        return None
    if all(w[0].isupper() or not w[0].isalpha() or w.lower() in _SMALL_WORDS for w in words):
        return 1, flat
    return None


def remove_toc(text: str, min_headings: int = 5, max_gap_words: int = 80) -> str:
    """Drop tables of contents: runs of headings with almost no body text between them."""
    pars = re.split(r"\n\s*\n", text)
    is_head = [heading_level(p) is not None for p in pars]
    drop: set[int] = set()
    i = 0
    while i < len(pars):
        if not is_head[i]:
            i += 1
            continue
        heads, gap, j = [i], 0, i + 1
        while j < len(pars):
            if is_head[j]:
                heads.append(j)
                gap = 0
            else:
                gap += len(pars[j].split())
                if gap > max_gap_words:
                    break
            j += 1
        if len(heads) >= min_headings:
            drop.update(range(heads[0], heads[-1]))
        i = heads[-1] + 1
    return "\n\n".join(p for k, p in enumerate(pars) if k not in drop)
