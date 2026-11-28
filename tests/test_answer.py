"""Prompt and answer-checking logic (no LLM or database needed)."""
from app.answer import DONT_KNOW, build_prompt, cited_numbers, is_dont_know
from app.retrieval import Hit


def hit(content):
    return Hit("id", 0.9, "ვადიანი ანაბარი", "პირობები", "https://x.test", content, False)


def test_prompt_numbers_sources_and_ends_with_question():
    prompt = build_prompt("რა არის მინიმუმი?", [hit("ა"), hit("ბ")])
    assert "[1] ვადიანი ანაბარი — პირობები\nა" in prompt
    assert "[2] ვადიანი ანაბარი — პირობები\nბ" in prompt
    assert prompt.endswith("კითხვა: რა არის მინიმუმი?")


def test_citations_are_extracted_once_each():
    assert cited_numbers("100 ლარი [1]. ვადა 3-24 თვე [3][1].") == [1, 3]
    assert cited_numbers("წყაროს გარეშე პასუხი") == []


def test_dont_know_sentence_is_detected_even_without_final_dot():
    assert is_dont_know(DONT_KNOW)
    assert is_dont_know(DONT_KNOW.rstrip("."))
    assert not is_dont_know("მინიმალური შენატანი 100 ლარია [1].")
