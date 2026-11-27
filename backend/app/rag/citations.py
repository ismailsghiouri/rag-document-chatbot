"""The sources of an answer: the context chunks, numbered as in the prompt. Pure functions."""

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from app.retrieval.types import RetrievedChunk

EXCERPT_MAX_LENGTH = 300

# `[1]`, `[2][3]` (two matches), and the `[1, 2]` / `[1; 2]` variants models also produce.
_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
# The same, with the spaces before it ("trois mois [1]." -> "trois mois.").
_CITATION_WITH_SPACE = re.compile(r"[ \t]*" + _CITATION.pattern)


@dataclass(frozen=True, slots=True)
class Source:
    # Number of the chunk in the prompt context, as cited in the answer.
    number: int
    chunk_id: int
    document_id: uuid.UUID
    filename: str
    page_start: int
    page_end: int
    excerpt: str
    # Whether the answer cites it. Uncited sources were retrieved but not used.
    cited: bool


def cited_numbers(answer: str, source_count: int) -> set[int]:
    """The source numbers cited in the answer, ignoring numbers with no matching source."""
    numbers = {
        int(number)
        for match in _CITATION.finditer(answer)
        for number in re.split(r"[,;]", match.group(1))
    }
    return {number for number in numbers if 1 <= number <= source_count}


def strip_citations(text: str) -> str:
    """The text without its `[1]`-style citation markers."""
    return _CITATION_WITH_SPACE.sub("", text)


def make_excerpt(content: str, max_length: int = EXCERPT_MAX_LENGTH) -> str:
    """The start of the chunk on one line, cut at a word boundary."""
    text = " ".join(content.split())
    if len(text) <= max_length:
        return text
    cut = text[: max_length - 1]
    # Keep whole words, unless the text is a single very long word.
    if " " in cut:
        cut = cut[: cut.rindex(" ")]
    return cut.rstrip(" ,;:.") + "…"


def build_sources(chunks: Sequence[RetrievedChunk], answer: str) -> list[Source]:
    """One source per context chunk, in the prompt order, flagged if the answer cites it."""
    cited = cited_numbers(answer, len(chunks))
    return [
        Source(
            number=number,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            excerpt=make_excerpt(chunk.content),
            cited=number in cited,
        )
        for number, chunk in enumerate(chunks, start=1)
    ]
