import pymupdf
import pytest

from app.ingestion.extraction import PDFExtractionError, extract_pages
from tests.pdf_utils import make_pdf


def test_pages_are_numbered_from_one(sample_pdf: bytes) -> None:
    pages = extract_pages(sample_pdf)

    assert [page.page_number for page in pages] == [1, 2, 3]


def test_text_stays_on_its_page(sample_pdf: bytes) -> None:
    pages = extract_pages(sample_pdf)

    assert "12,4 millions" in pages[1].text
    assert all("12,4 millions" not in page.text for page in (pages[0], pages[2]))
    assert "Lyon" in pages[2].text


def test_text_blocks_are_separated_by_a_blank_line() -> None:
    data = make_pdf([["Premier paragraphe.", "Second paragraphe."]])

    (page,) = extract_pages(data)

    assert page.text == "Premier paragraphe.\n\nSecond paragraphe."


def test_blank_page_keeps_page_numbering() -> None:
    data = make_pdf([["Page un."], [], ["Page trois."]])

    pages = extract_pages(data)

    assert [(p.page_number, p.text) for p in pages] == [
        (1, "Page un."),
        (2, ""),
        (3, "Page trois."),
    ]


def test_invalid_pdf_is_rejected() -> None:
    with pytest.raises(PDFExtractionError):
        extract_pages(b"this is not a pdf")


def test_password_protected_pdf_is_rejected() -> None:
    document = pymupdf.open(stream=make_pdf([["Secret."]]), filetype="pdf")
    encrypted = document.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user"
    )
    document.close()

    with pytest.raises(PDFExtractionError, match="password"):
        extract_pages(encrypted)
