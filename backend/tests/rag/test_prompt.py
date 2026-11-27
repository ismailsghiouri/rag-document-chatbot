from app.rag.prompt import (
    NOT_FOUND_ANSWER,
    SYSTEM_PROMPT,
    build_context,
    build_prompt,
    format_pages,
)
from tests.rag.factories import chunk


def test_format_pages_single_page_and_range() -> None:
    assert format_pages(4, 4) == "p. 4"
    assert format_pages(4, 5) == "p. 4-5"


def test_context_numbers_chunks_from_one_with_document_and_pages() -> None:
    chunks = [
        chunk(10, "  Le préavis est de trois mois.\n", filename="contrat.pdf", page_start=4),
        chunk(7, "Le loyer est payable le 1er.", filename="bail.pdf", page_start=2, page_end=3),
    ]

    assert build_context(chunks) == (
        "[1] contrat.pdf, p. 4 — Le préavis est de trois mois.\n\n"
        "[2] bail.pdf, p. 2-3 — Le loyer est payable le 1er."
    )


def test_prompt_contains_the_context_then_the_question() -> None:
    prompt = build_prompt("  Quel est le préavis ?  ", [chunk(1, "Trois mois.", page_start=4)])

    assert prompt == (
        "Contexte :\n\n[1] contrat.pdf, p. 4 — Trois mois.\n\nQuestion : Quel est le préavis ?"
    )


def test_system_prompt_states_the_grounding_citation_and_refusal_rules() -> None:
    assert "UNIQUEMENT" in SYSTEM_PROMPT
    assert "[1]" in SYSTEM_PROMPT
    assert f"« {NOT_FOUND_ANSWER} »" in SYSTEM_PROMPT
    assert NOT_FOUND_ANSWER == "Je ne trouve pas cette information dans vos documents."
    assert "langue de la question" in SYSTEM_PROMPT
