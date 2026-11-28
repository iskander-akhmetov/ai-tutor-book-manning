import json

import pytest

from aitutor.ingest import (
    build_manifest, chunk_document, clean_text, dehyphenate, extract_pdf, ingest_folder, load_chunks,
    remove_toc, save_chunks, split_sentences, strip_gutenberg_boilerplate, strip_headers_footers,
)
from aitutor.ingest.clean import heading_level
from aitutor.ingest.web import fetch_gutenberg, fetch_wikipedia, strip_wikipedia_tail
from aitutor.types import Document, PageText

GUTENBERG_SAMPLE = """\ufeffThe Project Gutenberg eBook of History of the Decline and Fall of the Roman Empire

Title: History of the Decline and Fall of the Roman Empire \u2014 Volume 1

Author: Edward Gibbon

*** START OF THE PROJECT GUTENBERG EBOOK HISTORY OF THE DECLINE AND FALL ***

Produced by David Reed and David Widger

      Chapter I: The Extent Of The Empire In The Age Of The
      Antoninies.\u2014Part I.

      In the second century of the Christian _\u00c6ra_, the empire of Rome
      comprehended the fairest part of the earth.

*** END OF THE PROJECT GUTENBERG EBOOK HISTORY OF THE DECLINE AND FALL ***

Section 1. General Terms of Use and Redistributing Project Gutenberg\u2122
"""


def _doc(text: str, *, paginated: bool = False, pages: list[PageText] | None = None) -> Document:
    return Document(id="d", title="Test", pages=pages or [PageText(1, text)], license="CC0",
                    meta={"paginated": paginated})


def test_clean_text_ligatures_whitespace_and_noise():
    text = "The \ufb01rst   emperor\u00a0was Augustus.\r\n~|^#@{}<>~|^\n\n\n\nNext paragraph."
    assert clean_text(text) == "The first emperor was Augustus.\n\nNext paragraph."


def test_clean_text_footnote_markers_only_when_asked():
    text = "a fortified city.66 As soon as the space\u00b9 was marked, in AD 476 Odoacer"
    assert clean_text(text, footnote_markers=True) == "a fortified city. As soon as the space was marked, in AD 476 Odoacer"
    assert "city.66" in clean_text(text)


def test_dehyphenate_joins_and_keeps_real_compounds():
    text = "the impe-\nrial army and a well-\nknown general, well-known to all; imperial power"
    assert dehyphenate(text) == "the imperial army and a well-known general, well-known to all; imperial power"
    assert dehyphenate("Byzan\u00ad\ntium") == "Byzantium"


BODY = [
    "Augustus kept the forms of the Republic while holding supreme power over the legions.",
    "Trajan extended the frontiers of the empire beyond the Danube into Dacia.",
    "Hadrian preferred to consolidate the provinces and built a wall across Britain.",
    "Marcus Aurelius spent much of his reign defending the northern frontier.",
    "Commodus abandoned the wars of his father and returned to the pleasures of Rome.",
]


def test_strip_headers_footers_removes_running_lines_and_page_numbers():
    pages = [PageText(i, f"THE DECLINE AND FALL\n{BODY[i - 1]}\n{BODY[i % 5]}\n{i + 10}") for i in range(1, 6)]
    out = strip_headers_footers(pages)
    assert all("DECLINE AND FALL" not in p.text for p in out)
    assert all(p.text.splitlines() == [BODY[p.page - 1], BODY[p.page % 5]] for p in out)
    assert out[2].text.startswith("Hadrian preferred")
    assert [p.page for p in out] == [1, 2, 3, 4, 5]


def test_headings_and_toc_removal():
    assert heading_level("== Later life ==") == (1, "Later life")
    assert heading_level("=== Vallum ===") == (2, "Vallum")
    assert heading_level("Chapter XV: Progress Of The Christian Religion.\u2014Part I.")[0] == 1
    assert heading_level("Augustus ruled from 27 BC until his death in AD 14.") is None
    assert heading_level("BENTINCK STREET, March 1, 1781.") is None
    assert heading_level("Preface By The Editor.") == (1, "Preface By The Editor.")
    toc = "\n\n".join(f"Chapter {r}: Title {r}" for r in ["I", "II", "III", "IV", "V"])
    body = "Chapter I: Title I\n\n" + "The empire of Rome comprehended the fairest part of the earth. " * 20
    cleaned = remove_toc(toc + "\n\n" + body)
    assert cleaned.count("Chapter I: Title I") == 1 and "Title III" not in cleaned


def test_split_sentences_respects_abbreviations():
    s = split_sentences("Rome fell in A.D. 476. Gibbon cites Dion, l. lxxvi. p. 1282. Notes by the Rev. H. H. Milman follow.")
    assert s == ["Rome fell in A.D. 476.", "Gibbon cites Dion, l. lxxvi. p. 1282.", "Notes by the Rev. H. H. Milman follow."]


def _long_doc() -> Document:
    sentences = [f"Sentence number {i} tells us something about emperor {i} and his reign." for i in range(60)]
    text = ("== Early empire ==\n" + " ".join(sentences[:30]) + "\n\n== Late empire ==\n" + " ".join(sentences[30:]))
    return _doc(text)


def test_sentence_chunks_overlap_and_keep_sentences_whole():
    chunks = chunk_document(_long_doc(), max_words=60, overlap_words=15, strategy="sentence")
    assert len(chunks) > 3
    for a, b in zip(chunks, chunks[1:]):
        last_sentence = split_sentences(a.text)[-1]
        assert b.text.startswith(last_sentence)
    assert all(c.meta["n_words"] <= 60 for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)


def test_section_strategy_never_crosses_headings():
    chunks = chunk_document(_long_doc(), max_words=60, overlap_words=15, strategy="section")
    assert {c.section for c in chunks} == {"Early empire", "Late empire"}
    for c in chunks:
        numbers = [int(w) for w in c.text.split() if w.isdigit()]
        assert all(n < 30 for n in numbers) or all(n >= 30 for n in numbers)


def test_fixed_strategy_windows():
    chunks = chunk_document(_long_doc(), max_words=50, overlap_words=10, strategy="fixed")
    words = [c.text.split() for c in chunks]
    assert all(len(w) <= 50 for w in words)
    assert words[0][-10:] == words[1][:10]


def test_chunk_provenance_pages_and_ids():
    pages = [PageText(41, "The camp of a Roman legion presented the appearance of a fortified city. " * 6),
             PageText(42, "Three legions were sufficient for Britain. " * 6)]
    doc = Document(id="gibbon-v1", title="Gibbon, Decline and Fall, Vol. 1", pages=pages,
                   url="https://www.gutenberg.org/ebooks/890", license="Public domain",
                   meta={"page_labels": ["x"] * 40 + ["41", "42"]})
    chunks = chunk_document(doc, max_words=80, overlap_words=20)
    assert chunks[0].id == "gibbon-v1-c0000" and chunks[0].page == 41
    assert any(c.meta.get("page_end") == 42 for c in chunks)
    assert chunks[0].meta["page_label"] == "41"
    assert all(c.source == doc.title and c.url == doc.url and c.meta["license"] == "Public domain" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_unpaginated_documents_have_no_page():
    chunks = chunk_document(_doc("One sentence here. Another one there."))
    assert chunks[0].page is None


def test_bad_arguments():
    with pytest.raises(ValueError):
        chunk_document(_doc("x."), strategy="paragraph")
    with pytest.raises(ValueError):
        chunk_document(_doc("x."), max_words=40, overlap_words=40)


def test_store_round_trip(tmp_path, rome_chunks):
    rome_chunks[0].meta = {"license": "Public domain", "note": "\u00c6ra"}
    path = tmp_path / "sub" / "chunks.jsonl"
    save_chunks(rome_chunks, path)
    assert load_chunks(path) == rome_chunks
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(rome_chunks) and "\u00c6ra" in lines[0]


def test_manifest(tmp_path, rome_chunks):
    path = tmp_path / "c.jsonl"
    save_chunks(rome_chunks, path)
    doc = Document(id="gibbon-1", title="Gibbon", pages=[PageText(1, "a b c")], license="Public domain")
    m = build_manifest([doc], rome_chunks, path)
    assert m["n_chunks"] == 5 and len(m["chunks_sha256"]) == 64
    assert m["documents"][0]["n_chunks"] == 2 and m["documents"][0]["license"] == "Public domain"


def test_gutenberg_boilerplate_and_cached_fetch(tmp_path):
    body = strip_gutenberg_boilerplate(GUTENBERG_SAMPLE)
    assert body.startswith("Chapter I:") and "Produced by" not in body and "Section 1." not in body
    assert "Christian \u00c6ra," in body
    (tmp_path / "gutenberg-890.txt").write_bytes(GUTENBERG_SAMPLE.replace("\n", "\r\n").encode("utf-8"))
    doc = fetch_gutenberg(890, cache_dir=tmp_path)
    assert doc.title.startswith("History of the Decline") and doc.meta["author"] == "Edward Gibbon"
    assert doc.url == "https://www.gutenberg.org/ebooks/890" and doc.license.startswith("Public domain")
    chunk = chunk_document(doc)[0]
    assert chunk.section.startswith("Chapter I:") and chunk.page is None


def test_wikipedia_tail_and_cached_fetch(tmp_path):
    page = {"title": "Hadrian's Wall", "lastrevid": 123, "revisions": [{"revid": 123}],
            "canonicalurl": "https://en.wikipedia.org/wiki/Hadrian%27s_Wall", "retrieved": "2026-10-04T00:00:00+00:00",
            "extract": "Hadrian's Wall was begun in AD 122.\n\n== Route ==\nIt ran from Wallsend to Bowness.\n\n"
                       "== See also ==\nAntonine Wall\n\n== References ==\nBirley 1963."}
    (tmp_path / "wikipedia-en-hadrian-s-wall.json").write_text(json.dumps(page), encoding="utf-8")
    doc = fetch_wikipedia("Hadrian's Wall", cache_dir=tmp_path)
    assert doc.license == "CC BY-SA 4.0" and doc.meta["revision_id"] == 123
    assert "Birley" not in doc.text and "Antonine" not in doc.text
    chunks = chunk_document(doc, strategy="section")
    assert [c.section for c in chunks] == [None, "Route"]
    assert strip_wikipedia_tail("A.\n== Notes ==\nB") == "A."
    leading_sources = "Lead.\n== Sources ==\nDio and the Historia Augusta.\n== Reign ==\nWars.\n== Notes ==\nn1"
    assert strip_wikipedia_tail(leading_sources) == leading_sources.rsplit("\n== Notes", 1)[0]


def test_ingest_folder_txt_with_sidecar(tmp_path):
    (tmp_path / "notes.txt").write_text("Page one about Trajan.\fPage two about Hadrian.", encoding="utf-8")
    (tmp_path / "notes.meta.json").write_text(json.dumps({"title": "Lecture notes", "license": "CC BY 4.0"}))
    out = tmp_path / "chunks.jsonl"
    chunks = ingest_folder(tmp_path, out, manifest_path=tmp_path / "manifest.json", max_words=5, overlap_words=0)
    assert [c.page for c in chunks] == [1, 2]
    assert chunks[0].source == "Lecture notes" and chunks[0].meta["license"] == "CC BY 4.0"
    assert load_chunks(out) == chunks
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["n_chunks"] == 2


def test_extract_pdf_with_generated_file(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "rome.pdf"
    doc = fitz.open()
    for i in range(1, 4):
        page = doc.new_page()
        page.insert_text((72, 60), "A HISTORY OF ROME")
        page.insert_text((72, 120), BODY[i])
        page.insert_text((72, 140), "Constantine founded Constantinople in AD 330 on the site of Byzantium.")
        page.insert_text((72, 780), str(i))
    doc.save(path)
    doc.close()
    pages = extract_pdf(path)
    assert [p.page for p in pages] == [1, 2, 3]
    assert "Constantinople" in pages[1].text
    stripped = strip_headers_footers(pages)
    assert all(p.text.splitlines()[0] == BODY[p.page] and "HISTORY" not in p.text for p in stripped)
    assert all(p.text.splitlines()[-1].startswith("Constantine") for p in stripped)
    chunks = ingest_folder(tmp_path, tmp_path / "c.jsonl", max_words=30, overlap_words=0)
    assert chunks[0].page == 1 and chunks[0].meta["license"] == "unknown"
