"""Text cleaning: repeated headers/footers, hyphenation, line wraps and whitespace.

Input text follows the convention of `extraction.extract_pages`: paragraphs separated by a
blank line, visual lines separated by a single newline. The output keeps the paragraph
separators (used by the chunker) and unwraps the visual lines inside each paragraph.
"""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

from app.ingestion.extraction import PageText

# Number of non-empty lines inspected at the top and at the bottom of each page.
EDGE_LINES = 2
# A top/bottom line is a header/footer when it appears on at least this share of the pages
# (and on at least 2 pages).
REPEATED_LINE_MIN_RATIO = 0.5

_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n\s*")
_HYPHENATED_LINE_BREAK = re.compile(r"(\w)-[ \t]*\n[ \t]*(\w)")
_LIST_ITEM = re.compile(r"^\s*(?:[-•*\u2013·▪]|\d+[.)])\s+")
_HORIZONTAL_SPACES = re.compile(r"[^\S\n]+")
_DIGITS = re.compile(r"\d+")


def clean_pages(pages: Sequence[PageText]) -> list[PageText]:
    """Clean every page, removing the lines repeated at the top/bottom of the pages."""
    normalized = [replace(page, text=_normalize_unicode(page.text)) for page in pages]
    repeated = _find_repeated_edge_lines(normalized)
    return [
        replace(page, text=clean_text(_strip_edge_lines(page.text, repeated)))
        for page in normalized
    ]


def clean_text(text: str) -> str:
    """Fix hyphenation, unwrap visual lines and normalize whitespace of a single page."""
    text = _normalize_unicode(text)
    text = _HYPHENATED_LINE_BREAK.sub(_join_hyphenated, text)
    paragraphs = (_unwrap_lines(p) for p in _PARAGRAPH_BREAK.split(text))
    return "\n\n".join(p for p in paragraphs if p)


def _normalize_unicode(text: str) -> str:
    # NFKC expands ligatures (ﬁ -> fi) and turns non-breaking spaces into plain spaces.
    return unicodedata.normalize("NFKC", text).replace("­", "")


def _join_hyphenated(match: re.Match[str]) -> str:
    # "infor-\nmation" -> "information", but "Jean-\nPierre" keeps its hyphen.
    before, after = match.group(1), match.group(2)
    return f"{before}{after}" if after.islower() else f"{before}-{after}"


def _unwrap_lines(paragraph: str) -> str:
    lines = [_HORIZONTAL_SPACES.sub(" ", line).strip() for line in paragraph.split("\n")]
    unwrapped = ""
    for line in lines:
        if not line:
            continue
        if not unwrapped:
            unwrapped = line
        elif _LIST_ITEM.match(line):
            unwrapped += "\n" + line
        else:
            unwrapped += " " + line
    return unwrapped


def _line_key(line: str) -> str:
    """Comparison key so that "Page 3 / 10" and "Page 4 / 10" are the same footer."""
    return _DIGITS.sub("#", " ".join(line.lower().split()))


def _edge_lines(text: str) -> list[str]:
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) <= 2 * EDGE_LINES:
        return lines
    return lines[:EDGE_LINES] + lines[-EDGE_LINES:]


def _find_repeated_edge_lines(pages: Sequence[PageText]) -> set[str]:
    counts: Counter[str] = Counter()
    for page in pages:
        counts.update({_line_key(line) for line in _edge_lines(page.text)})
    threshold = max(2, math.ceil(REPEATED_LINE_MIN_RATIO * len(pages)))
    return {key for key, count in counts.items() if count >= threshold}


def _strip_edge_lines(text: str, repeated: set[str]) -> str:
    """Remove repeated lines among the first/last `EDGE_LINES` non-empty lines of a page."""
    if not repeated:
        return text
    lines = text.split("\n")
    _drop_repeated(lines, range(len(lines)), repeated)
    _drop_repeated(lines, range(len(lines) - 1, -1, -1), repeated)
    return "\n".join(lines)


def _drop_repeated(lines: list[str], order: range, repeated: set[str]) -> None:
    """Blank the leading repeated lines met in `order`, skipping empty ones, in place."""
    inspected = 0
    for i in order:
        if not lines[i].strip():
            continue
        if inspected == EDGE_LINES or _line_key(lines[i]) not in repeated:
            return
        lines[i] = ""
        inspected += 1
