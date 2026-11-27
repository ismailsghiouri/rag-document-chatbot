"""Recursive, paragraph-aware chunking that keeps track of the source pages.

Algorithm
---------
1. The cleaned pages are concatenated into one text (pages joined by a blank line, i.e. a
   page break is also a paragraph break). We remember the offset where each page starts,
   so that any character offset can be mapped back to its page.
2. **Recursive split, without overlap.** A span longer than the budget is cut at the
   coarsest separator it contains: paragraphs, then lines, then sentences, then words (and
   as a last resort, in the middle). Consecutive pieces of the same level are merged back
   greedily while they fit, so chunks are made of whole paragraphs whenever possible.
   The budget is `chunk_size - chunk_overlap`, leaving room for step 3.
3. **Overlap.** Each chunk (except the first) is extended backwards with the tail of the
   previous one: up to `chunk_overlap` tokens, starting on a sentence boundary when there
   is one in that window, on a word boundary otherwise.
4. Each chunk is a `[start, end)` span of the concatenated text, so its pages are simply
   the pages of its first and last characters.

Token counting is injectable: the default is a fast, dependency-free approximation (words
and punctuation marks); a real tokenizer can be passed to count exactly.
"""

import bisect
import itertools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.ingestion.extraction import PageText

TokenCounter = Callable[[str], int]

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50

_PAGE_SEPARATOR = "\n\n"
# From coarsest to finest. A piece ends right after its separator.
_SEPARATORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\n\s*\n\s*"),  # paragraphs
    re.compile(r"\n\s*"),  # lines (e.g. list items)
    re.compile(r"(?<=[.!?…])\s+"),  # sentences
    re.compile(r"\s+"),  # words
)
_TOKEN = re.compile(r"\w+|[^\w\s]")
_WORD = re.compile(r"\S+")
_SENTENCE_START = re.compile(r"(?:(?<=[.!?…])\s+|\n\s*)(?=\S)")


def approximate_token_count(text: str) -> int:
    """Count words and punctuation marks.

    Subword tokenizers usually produce somewhat more tokens than this (especially for long
    or rare words), so chunk sizes are approximate when this counter is used.
    """
    return len(_TOKEN.findall(text))


@dataclass(frozen=True, slots=True)
class TextChunk:
    index: int
    content: str
    # 1-indexed pages of the first and last characters of the chunk.
    page_start: int
    page_end: int
    token_count: int


@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    tokens: int


def chunk_pages(
    pages: Sequence[PageText],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    count_tokens: TokenCounter = approximate_token_count,
) -> list[TextChunk]:
    """Split cleaned pages into chunks of at most `chunk_size` tokens (overlap included)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    text, page_offsets, page_numbers = _concatenate(pages)
    if not text:
        return []

    def page_at(offset: int) -> int:
        return page_numbers[bisect.bisect_right(page_offsets, offset) - 1]

    splitter = _RecursiveSplitter(text, chunk_size - chunk_overlap, count_tokens)
    spans = splitter.split(0, len(text))

    chunks: list[TextChunk] = []
    for i, span in enumerate(spans):
        start = span.start
        if i > 0:
            start = _overlap_start(
                text, spans[i - 1].start, span.start, chunk_overlap, count_tokens
            )
        start, end = _strip(text, start, span.end)
        if start == end:
            continue
        content = text[start:end]
        chunks.append(
            TextChunk(
                index=len(chunks),
                content=content,
                page_start=page_at(start),
                page_end=page_at(end - 1),
                token_count=count_tokens(content),
            )
        )
    return chunks


def _concatenate(pages: Sequence[PageText]) -> tuple[str, list[int], list[int]]:
    """Join non-empty pages; return the text, the start offset and the number of each page."""
    parts: list[str] = []
    offsets: list[int] = []
    numbers: list[int] = []
    position = 0
    for page in pages:
        page_text = page.text.strip()
        if not page_text:
            continue
        if parts:
            parts.append(_PAGE_SEPARATOR)
            position += len(_PAGE_SEPARATOR)
        offsets.append(position)
        numbers.append(page.page_number)
        parts.append(page_text)
        position += len(page_text)
    return "".join(parts), offsets, numbers


class _RecursiveSplitter:
    def __init__(self, text: str, budget: int, count_tokens: TokenCounter) -> None:
        self._text = text
        self._budget = budget
        self._count = count_tokens

    def split(self, start: int, end: int, level: int = 0) -> list[_Span]:
        """Cut `text[start:end]` into contiguous spans of at most `budget` tokens."""
        tokens = self._count(self._text[start:end])
        if tokens <= self._budget:
            return [_Span(start, end, tokens)]
        if level == len(_SEPARATORS):
            middle = (start + end) // 2
            return self.split(start, middle, level) + self.split(middle, end, level)

        pieces = self._pieces(start, end, _SEPARATORS[level])
        if len(pieces) == 1:
            return self.split(start, end, level + 1)

        result: list[_Span] = []
        group: list[_Span] = []
        for piece in pieces:
            if piece.tokens <= self._budget:
                group.append(piece)
                continue
            # Too big: close the current group, then split this piece more finely.
            result.extend(self._merge(group))
            group = []
            result.extend(self.split(piece.start, piece.end, level + 1))
        result.extend(self._merge(group))
        return result

    def _pieces(self, start: int, end: int, separator: re.Pattern[str]) -> list[_Span]:
        cuts = [m.end() for m in separator.finditer(self._text, start, end) if m.end() < end]
        bounds = [start, *cuts, end]
        return [
            _Span(a, b, self._count(self._text[a:b]))
            for a, b in itertools.pairwise(bounds)
            if a < b
        ]

    def _merge(self, pieces: list[_Span]) -> list[_Span]:
        """Greedily merge consecutive pieces while the total stays within the budget."""
        merged: list[_Span] = []
        for piece in pieces:
            if merged and merged[-1].tokens + piece.tokens <= self._budget:
                last = merged[-1]
                merged[-1] = _Span(last.start, piece.end, last.tokens + piece.tokens)
            else:
                merged.append(piece)
        return merged


def _overlap_start(
    text: str, previous_start: int, start: int, overlap: int, count_tokens: TokenCounter
) -> int:
    """Offset where the chunk starting at `start` should begin to overlap its predecessor."""
    if overlap == 0:
        return start
    new_start = start
    for word in reversed(list(_WORD.finditer(text, previous_start, start))):
        if count_tokens(text[word.start() : start]) > overlap:
            break
        new_start = word.start()
    # Prefer whole sentences: move to the first sentence start inside the window, if any.
    sentence = _SENTENCE_START.search(text, new_start, start)
    if sentence is not None and new_start < sentence.end() < start:
        return sentence.end()
    return new_start


def _strip(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end
