"""Compare the three chunking strategies on the cached Roman corpus (Chapter 2, Table 2.x).

Run scripts/download_corpus.py first; this script reads only data/raw/ and makes no network requests.
"""
from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aitutor.ingest import chunk_document  # noqa: E402
from download_corpus import GIBBON_VOLUMES, WIKI_TITLES, fetch_gutenberg, fetch_wikipedia  # noqa: E402

_END = re.compile(r"[.!?][\"'\u201d\u2019)\]]*\s*$")


def load_docs(raw: Path) -> list:
    docs = []
    with httpx.Client() as client:
        for vol, book_id in GIBBON_VOLUMES.items():
            doc = fetch_gutenberg(book_id, cache_dir=raw, client=client)
            doc.id, doc.title = f"gibbon-v{vol}", f"Gibbon, Decline and Fall, Vol. {vol}"
            docs.append(doc)
        for title in WIKI_TITLES:
            docs.append(fetch_wikipedia(title, cache_dir=raw, client=client))
    return docs


def main() -> int:
    docs = load_docs(Path("data/raw"))
    print(f"{len(docs)} documents, {sum(len(d.text.split()) for d in docs):,} words")
    for strategy in ("fixed", "sentence", "section"):
        chunks = [c for d in docs for c in chunk_document(d, max_words=220, overlap_words=40, strategy=strategy)]
        words = [len(c.text.split()) for c in chunks]
        mid = sum(not _END.search(c.text) for c in chunks) / len(chunks)
        print(f"{strategy:9s} {len(chunks):6,d} {statistics.fmean(words):6.1f} {statistics.median(words):5.0f} {mid:6.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
