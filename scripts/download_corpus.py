"""Download the Roman-history corpus and build data/chunks_rome_en.jsonl.

Sources: Gibbon's *Decline and Fall* (six volumes, Project Gutenberg, public
domain) and English Wikipedia articles (CC BY-SA 4.0). Raw downloads are cached
in data/raw/, so a second run makes no network requests.

    python scripts/download_corpus.py
    python scripts/download_corpus.py --strategy section --max-words 180
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aitutor.ingest import build_manifest, chunk_document, save_chunks, write_manifest  # noqa: E402
from aitutor.ingest.web import GUTENBERG_URL, USER_AGENT, fetch_gutenberg, fetch_wikipedia, slugify  # noqa: E402

# Milman's 1845 edition without footnotes; #731-#736 is the same text with footnotes inline.
GIBBON_VOLUMES = {1: 890, 2: 891, 3: 892, 4: 893, 5: 894, 6: 895}

WIKI_TITLES = [
    "Roman Empire", "Pax Romana", "Principate", "Augustus", "Julio-Claudian dynasty", "Tiberius",
    "Caligula", "Claudius", "Nero", "Year of the Four Emperors", "Flavian dynasty", "Vespasian",
    "Nerva–Antonine dynasty", "Trajan", "Hadrian", "Hadrian's Wall", "Marcus Aurelius", "Commodus",
    "Severan dynasty", "Septimius Severus", "Caracalla", "Crisis of the Third Century", "Aurelian",
    "Diocletian", "Tetrarchy", "Constantine the Great", "Edict of Milan", "Constantinople",
    "Julian (emperor)", "Theodosius I", "Battle of Adrianople", "Sack of Rome (410)", "Alaric I",
    "Attila", "Fall of the Western Roman Empire", "Romulus Augustulus", "Odoacer", "Justinian I",
    "Byzantine Empire", "Praetorian Guard", "Imperial Roman army", "Roman Senate",
    # articles that the evaluation questions in eval_sets/rome_en.jsonl cite as their sources
    "Assassination of Julius Caesar", "Battle of the Milvian Bridge", "Battle of the Catalaunian Plains",
    "Belisarius", "Constantine XI Palaiologos", "Constitutio Antoniniana", "Corpus Juris Civilis",
    "Didius Julianus", "Diocletian's Palace", "Fall of Constantinople", "Flavius Aetius", "Gaiseric",
    "Gothic War (376–382)", "Greek fire", "Hagia Sophia", "Ravenna", "Sack of Rome (455)",
    "Theodoric the Great", "Valens",
]

log = logging.getLogger("download_corpus")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--strategy", default="sentence", choices=["fixed", "sentence", "section"])
    ap.add_argument("--max-words", type=int, default=220)
    ap.add_argument("--overlap-words", type=int, default=40)
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between network requests")
    ap.add_argument("--gutenberg-url", default=GUTENBERG_URL, help="URL template with {id}, e.g. a mirror")
    ap.add_argument("--no-gibbon", action="store_true")
    ap.add_argument("--no-wikipedia", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    data = Path(args.data_dir)
    raw = data / "raw"
    docs = []
    with httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60) as client:
        def polite(fetch, *a, cache_file: Path, **kw):
            fresh = not cache_file.exists()
            doc = fetch(*a, cache_dir=raw, client=client, **kw)
            if fresh:
                time.sleep(args.delay)
            return doc

        if not args.no_gibbon:
            for vol, book_id in GIBBON_VOLUMES.items():
                doc = polite(fetch_gutenberg, book_id, base_url=args.gutenberg_url,
                             cache_file=raw / f"gutenberg-{book_id}.txt")
                doc.id = f"gibbon-v{vol}"
                doc.title = f"Gibbon, Decline and Fall, Vol. {vol}"
                docs.append(doc)
                log.info("Gibbon vol. %d (#%d): %d words", vol, book_id, len(doc.text.split()))
        if not args.no_wikipedia:
            for title in WIKI_TITLES:
                try:
                    doc = polite(fetch_wikipedia, title, cache_file=raw / f"wikipedia-en-{slugify(title)}.json")
                except Exception as exc:
                    log.error("skipping %r: %s", title, exc)
                    continue
                docs.append(doc)
                log.info("%s: %d words", doc.title, len(doc.text.split()))

    chunks = [
        c for d in docs
        for c in chunk_document(d, max_words=args.max_words, overlap_words=args.overlap_words, strategy=args.strategy)
    ]
    out = data / "chunks_rome_en.jsonl"
    save_chunks(chunks, out)
    manifest = build_manifest(docs, chunks, out)
    manifest["chunking"] = {"strategy": args.strategy, "max_words": args.max_words, "overlap_words": args.overlap_words}
    write_manifest(manifest, data / "corpus_manifest.json")
    log.info("%d documents, %d chunks, %d words -> %s", len(docs), len(chunks), manifest["n_words"], out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
