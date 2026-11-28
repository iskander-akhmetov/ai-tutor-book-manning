"""Split documents into chunks that carry their provenance."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from ..types import Chunk, Document
from .clean import heading_level

STRATEGIES = ("fixed", "sentence", "section")
_ABBREVIATIONS = {
    "mr", "mrs", "dr", "st", "vol", "vols", "ch", "chap", "cf", "etc", "c", "ca", "l", "p", "pp",
    "no", "fig", "esq", "rev", "viz", "vs", "lib", "ibid", "op", "cit", "jr", "sr", "mt",
}
_SENTENCE_END = re.compile(r"([.!?\u2026][\"'\u2019\u201d)\]]*)\s+(?=[\"'\u2018\u201c(\[]?[A-Z0-9])")


@dataclass
class _Unit:
    text: str
    page: int | None
    section: str | None
    words: int


def split_sentences(text: str) -> list[str]:
    """Rule-based English sentence splitter that respects initials and common abbreviations."""
    text = " ".join(text.split())
    out, start = [], 0
    for m in _SENTENCE_END.finditer(text):
        last = text[start:m.end(1)].rsplit(" ", 1)[-1].lower().rstrip(".!?\u2026\"'\u2019\u201d)]")
        if last in _ABBREVIATIONS or re.fullmatch(r"[a-z]|(?:[a-z]\.)+[a-z]", last):
            continue
        out.append(text[start:m.end(1)])
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def _units(doc: Document, max_words: int) -> list[_Unit]:
    paginated = doc.meta.get("paginated", True)
    stack: list[str] = []
    units: list[_Unit] = []

    def set_heading(level: int, title: str) -> None:
        del stack[level - 1:]
        stack.extend([""] * (level - 1 - len(stack)))
        stack.append(title)

    def add(lines: list[str], page: int | None) -> None:
        section = " > ".join(s for s in stack if s) or None
        for sent in split_sentences(" ".join(lines)):
            words = sent.split()
            for k in range(0, len(words), max_words):
                piece = words[k:k + max_words]
                units.append(_Unit(" ".join(piece), page, section, len(piece)))

    for p in doc.pages:
        page = p.page if paginated else None
        for par in re.split(r"\n\s*\n", p.text):
            head = heading_level(par)
            if head:
                set_heading(*head)
                continue
            buf: list[str] = []
            for line in par.splitlines():
                head = heading_level(line, line_only=True)
                if head:
                    add(buf, page)
                    buf = []
                    set_heading(*head)
                elif line.strip():
                    buf.append(line.strip())
            add(buf, page)
    return units


def _make_chunk(doc: Document, index: int, parts: list[_Unit], strategy: str) -> Chunk:
    text = " ".join(u.text for u in parts)
    pages = [u.page for u in parts if u.page is not None]
    weight: Counter[str | None] = Counter()
    for u in parts:
        weight[u.section] += u.words
    meta: dict = {"strategy": strategy, "n_words": len(text.split()), "license": doc.license}
    if pages and pages[-1] != pages[0]:
        meta["page_end"] = pages[-1]
    labels = doc.meta.get("page_labels")
    if pages and labels and 0 < pages[0] <= len(labels):
        meta["page_label"] = labels[pages[0] - 1]
    if "revision_id" in doc.meta:
        meta["revision_id"] = doc.meta["revision_id"]
    return Chunk(
        id=f"{doc.id}-c{index:04d}", doc_id=doc.id, text=text, source=doc.title,
        page=pages[0] if pages else None, section=weight.most_common(1)[0][0],
        lang=doc.lang, url=doc.url, meta=meta,
    )


def _tail(units: list[_Unit], budget: int) -> list[_Unit]:
    out: list[_Unit] = []
    for u in reversed(units):
        if sum(x.words for x in out) + u.words > budget:
            break
        out.insert(0, u)
    return out


def _pack(units: list[_Unit], max_words: int, overlap_words: int, hard_sections: bool) -> list[list[_Unit]]:
    groups: list[list[_Unit]] = []
    cur: list[_Unit] = []
    size = fresh = 0
    for u in units:
        boundary = hard_sections and bool(cur) and u.section != cur[-1].section
        if fresh and (boundary or size + u.words > max_words):
            groups.append(cur)
            cur = [] if boundary else _tail(cur, min(overlap_words, max_words - u.words))
            size, fresh = sum(x.words for x in cur), 0
        cur.append(u)
        size += u.words
        fresh += 1
    if fresh:
        groups.append(cur)
    return groups


def _fixed(units: list[_Unit], max_words: int, overlap_words: int) -> list[list[_Unit]]:
    words = [(w, k) for k, u in enumerate(units) for w in u.text.split()]
    step = max(1, max_words - overlap_words)
    groups = []
    for start in range(0, len(words), step):
        window = words[start:start + max_words]
        parts: list[_Unit] = []
        for w, k in window:
            if parts and parts[-1].page == units[k].page and parts[-1].section == units[k].section:
                parts[-1].text += " " + w
                parts[-1].words += 1
            else:
                parts.append(_Unit(w, units[k].page, units[k].section, 1))
        groups.append(parts)
        if start + max_words >= len(words):
            break
    return groups


def chunk_document(
    doc: Document, *, max_words: int = 220, overlap_words: int = 40, strategy: str = "sentence"
) -> list[Chunk]:
    """Split a document into chunks of at most about ``max_words`` words.

    ``fixed`` cuts blind word windows; ``sentence`` packs whole sentences and
    repeats about ``overlap_words`` words between neighbours; ``section`` does
    the same but never lets a chunk cross a heading.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must be >= 0 and smaller than max_words")
    units = _units(doc, max_words)
    if strategy == "fixed":
        groups = _fixed(units, max_words, overlap_words)
    else:
        groups = _pack(units, max_words, overlap_words, hard_sections=strategy == "section")
    return [_make_chunk(doc, i, g, strategy) for i, g in enumerate(groups)]
