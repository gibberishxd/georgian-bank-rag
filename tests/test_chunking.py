"""Chunker tests on a small made-up page (data/raw is not committed)."""
from app.chunking import chunk_document, parse_front_matter

PAGE = """---
title: ვადიანი ანაბარი
url: https://example.test/term
category: deposits
collected: 2026-11-26
---

ვადიანი ანაბარი

შეინახე თანხა ბანკში და მიიღე სარგებელი. ეს არის შესავალი ტექსტი, რომელიც საკმარისად გრძელია, რომ ცალკე ნაწილად დარჩეს და არ გაერთიანდეს შემდეგ სექციასთან, რადგან ასე მუშაობს წესი.

სარგებელი ვადის ბოლოს გატანით

<!-- transcribed from image: https://img.test/table1 -->
ვადიანი ანაბარი, 3 თვე: GEL: ნომინალური 9.35%
ვადიანი ანაბარი, 4 თვე: GEL: ნომინალური 9.35%

რა ხდება ანაბრის ვადის გასვლის შემდეგ?
თუ არ გსურს ანაბრის დახურვა, ის ავტომატურად განახლდება იმავე ვადით, განახლების დღეს ბანკში მოქმედი სტანდარტული პირობებით. ეს ტექსტი საკმარისად გრძელია.
"""


def write_page(tmp_path):
    path = tmp_path / "deposit_term.md"
    path.write_text(PAGE, encoding="utf-8")
    return path


def test_front_matter_is_parsed_and_url_keeps_its_colon():
    meta, body = parse_front_matter(PAGE)
    assert meta["url"] == "https://example.test/term"
    assert meta["category"] == "deposits"
    assert "collected" not in body


def test_every_chunk_carries_document_metadata(tmp_path):
    for c in chunk_document(write_page(tmp_path)):
        assert (c.doc_id, c.title, c.url) == (
            "deposit_term", "ვადიანი ანაბარი", "https://example.test/term")


def test_table_rows_are_separate_chunks_marked_as_from_image(tmp_path):
    rows = [c for c in chunk_document(write_page(tmp_path)) if c.from_image]
    assert [r.content for r in rows] == [
        "ვადიანი ანაბარი, 3 თვე: GEL: ნომინალური 9.35%",
        "ვადიანი ანაბარი, 4 თვე: GEL: ნომინალური 9.35%",
    ]
    assert all(r.image_url == "https://img.test/table1" for r in rows)
    assert all("სარგებელი ვადის ბოლოს გატანით" in r.section for r in rows)


def test_transcription_comment_never_reaches_embedded_text(tmp_path):
    for c in chunk_document(write_page(tmp_path)):
        assert "<!--" not in c.embed_text and "img.test" not in c.embed_text


def test_faq_question_becomes_the_section_of_its_answer(tmp_path):
    faq = [c for c in chunk_document(write_page(tmp_path))
           if c.section == "რა ხდება ანაბრის ვადის გასვლის შემდეგ?"]
    assert len(faq) == 1 and "ავტომატურად განახლდება" in faq[0].content


def test_chunk_ids_are_stable_across_runs(tmp_path):
    path = write_page(tmp_path)
    assert [c.id for c in chunk_document(path)] == [c.id for c in chunk_document(path)]
