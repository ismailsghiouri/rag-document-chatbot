"""PDF text extraction with PyMuPDF, one entry per page."""

from dataclasses import dataclass

import pymupdf

# PyMuPDF block tuples: (x0, y0, x1, y1, text, block_no, block_type); type 0 = text, 1 = image.
_TEXT_BLOCK = 0


class PDFExtractionError(ValueError):
    """Raised when a file cannot be read as a PDF."""


@dataclass(frozen=True, slots=True)
class PageText:
    # 1-indexed, as displayed to the user in citations.
    page_number: int
    text: str


def extract_pages(data: bytes) -> list[PageText]:
    """Extract the raw text of every page of a PDF given as bytes.

    Text blocks are joined with a blank line so that the paragraph structure detected by
    PyMuPDF survives until chunking; lines inside a block stay separated by a single newline.
    Pages without text (e.g. scanned images) are returned with an empty string so that page
    numbering is never shifted.
    """
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        raise PDFExtractionError("not a valid PDF file") from exc

    with document:
        if document.needs_pass:
            raise PDFExtractionError("the PDF is password-protected")
        pages: list[PageText] = []
        for index, page in enumerate(document):
            blocks = page.get_text("blocks", sort=True)
            texts = [str(block[4]).strip() for block in blocks if block[6] == _TEXT_BLOCK]
            pages.append(PageText(page_number=index + 1, text="\n\n".join(t for t in texts if t)))
    return pages
