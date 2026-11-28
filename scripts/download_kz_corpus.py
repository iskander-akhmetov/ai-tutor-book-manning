"""Download the Kazakhstan-history corpus from English, Russian and Kazakh Wikipedia.

Seed titles are English; their Russian and Kazakh counterparts are found
through interlanguage links, so the three sub-corpora cover the same topics.

    python scripts/download_kz_corpus.py            # writes data/raw/kz/ and data/chunks_kz.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEED_TITLES_EN = [
    "Kazakh Khanate", "History of Kazakhstan", "Kerei Khan", "Janibek Khan", "Kasym Khan",
    "Haqnazar Khan", "Tauke Khan", "Ablai Khan", "Kenesary Qasymuly", "Abu'l-Khayr Khan",
    "Abul Khair Khan", "Jüz", "Kazakh–Dzungar Wars", "Kazakh–Dzungar War (1723–1730)",
    "Battle of Bulanty", "Dzungar Khanate", "Golden Horde", "White Horde", "Alash Autonomy",
    "Alikhan Bukeikhanov", "Kazakh Soviet Socialist Republic", "Kazakh famine of 1930–1933",
    "Jeltoqsan", "Semipalatinsk Test Site", "Turkistan (city)", "Bukey Horde", "Töle Biy",
    "Kazakh Autonomous Socialist Soviet Republic", "Mausoleum of Khoja Ahmed Yasawi",
]
LANGS = ("en", "ru", "kk")
CHUNK_WORDS = {"en": 220, "ru": 180, "kk": 160}
USER_AGENT = "ai-tutor-book/0.1 (https://github.com/iskander-akhmetov/ai-tutor-book)"


def api(client: httpx.Client, lang: str, **params) -> dict:
    params = {"action": "query", "format": "json", "formatversion": "2", **params}
    r = client.get(f"https://{lang}.wikipedia.org/w/api.php", params=params)
    r.raise_for_status()
    return r.json()


def resolve_titles(client: httpx.Client, titles: list[str]) -> list[dict[str, str]]:
    """Map each English seed title to its ru and kk titles (missing ones are skipped)."""
    rows: dict[str, dict[str, str]] = {}
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        for lg in ("ru", "kk"):
            data = api(client, "en", titles="|".join(batch), prop="langlinks", lllang=lg,
                       lllimit="max", redirects="1")
            for page in data["query"]["pages"]:
                if page.get("missing"):
                    if lg == "ru":
                        print(f"  missing on en: {page['title']}", file=sys.stderr)
                    continue
                row = rows.setdefault(page["title"], {"en": page["title"]})
                for ll in page.get("langlinks", []):
                    row[lg] = ll["title"]
    return list(rows.values())


def slug(title: str) -> str:
    return re.sub(r"[^\w]+", "_", title, flags=re.UNICODE).strip("_")[:80]


def main() -> None:
    from aitutor.ingest.chunk import chunk_document
    from aitutor.ingest.clean import clean_text
    from aitutor.ingest.store import save_chunks
    from aitutor.ingest.web import fetch_wikipedia

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/chunks_kz.jsonl")
    ap.add_argument("--raw", default="data/raw/kz")
    ap.add_argument("--langs", default=",".join(LANGS))
    args = ap.parse_args()
    langs = args.langs.split(",")

    raw = Path(args.raw)
    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=60) as client:
        table = resolve_titles(client, SEED_TITLES_EN)

    manifest, chunks = [], []
    for row in table:
        for lang in langs:
            title = row.get(lang)
            if not title:
                continue
            doc = fetch_wikipedia(title, lang=lang)
            doc.pages = [type(p)(page=p.page, text=clean_text(p.text)) for p in doc.pages]
            doc.lang = lang
            doc.meta["group"] = slug(row["en"])
            path = raw / lang / f"{slug(title)}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(doc.text, encoding="utf-8")
            doc_chunks = chunk_document(doc, max_words=CHUNK_WORDS[lang], overlap_words=CHUNK_WORDS[lang] // 5)
            for c in doc_chunks:
                c.lang = lang
                c.meta["group"] = doc.meta["group"]
            chunks.extend(doc_chunks)
            manifest.append({"lang": lang, "title": title, "group": doc.meta["group"], "url": doc.url,
                             "license": doc.license or "CC BY-SA 4.0", "words": len(doc.text.split()),
                             "chunks": len(doc_chunks)})
            print(f"{lang}  {len(doc_chunks):4d} chunks  {title}")
            time.sleep(0.2)

    save_chunks(chunks, args.out)
    (raw / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    per_lang = {lg: sum(1 for m in manifest if m["lang"] == lg) for lg in langs}
    print(f"articles per language: {per_lang}; chunks: {len(chunks)} -> {args.out}")


if __name__ == "__main__":
    main()
