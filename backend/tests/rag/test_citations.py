import pytest

from app.rag.citations import build_sources, cited_numbers, make_excerpt, strip_citations
from tests.rag.factories import DOCUMENT_ID, chunk


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Le préavis est de trois mois [1].", {1}),
        ("Trois mois [1][3], payable d'avance [2].", {1, 2, 3}),
        ("Trois mois [1, 3] ou [2; 3].", {1, 2, 3}),
        ("Je ne trouve pas cette information dans vos documents.", set()),
        # Out of range, or not a citation.
        ("Voir [0], [4], [12] et [a].", set()),
    ],
)
def test_cited_numbers(answer: str, expected: set[int]) -> None:
    assert cited_numbers(answer, source_count=3) == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Trois mois [1].", "Trois mois."),
        ("Trois mois [1][2], payables [3, 4].", "Trois mois, payables."),
        ("Sans citation.", "Sans citation."),
        ("Article [L. 1234-1] du code.", "Article [L. 1234-1] du code."),
    ],
)
def test_strip_citations(answer: str, expected: str) -> None:
    assert strip_citations(answer) == expected


def test_excerpt_keeps_short_content_on_one_line() -> None:
    assert make_excerpt("  Le préavis\n est   de trois mois. ") == "Le préavis est de trois mois."


def test_excerpt_is_cut_at_a_word_boundary() -> None:
    excerpt = make_excerpt("Le préavis est de trois mois, payable d'avance.", max_length=20)

    assert excerpt == "Le préavis est de…"
    assert len(excerpt) <= 20


def test_excerpt_cuts_a_single_long_word() -> None:
    assert make_excerpt("x" * 50, max_length=10) == "x" * 9 + "…"


def test_sources_follow_the_context_order_and_flag_the_cited_ones() -> None:
    chunks = [
        chunk(10, "Le préavis est de trois mois.", filename="contrat.pdf", page_start=4),
        chunk(7, "Le loyer est payable le 1er.", filename="bail.pdf", page_start=2, page_end=3),
    ]

    first, second = build_sources(chunks, "Trois mois [1].")

    assert (first.number, first.chunk_id, first.cited) == (1, 10, True)
    assert (first.document_id, first.filename) == (DOCUMENT_ID, "contrat.pdf")
    assert (first.page_start, first.page_end) == (4, 4)
    assert first.excerpt == "Le préavis est de trois mois."
    assert (second.number, second.chunk_id, second.cited) == (2, 7, False)
    assert (second.filename, second.page_start, second.page_end) == ("bail.pdf", 2, 3)
