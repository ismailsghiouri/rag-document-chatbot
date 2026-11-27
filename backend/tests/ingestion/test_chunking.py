import itertools
import re

import pytest

from app.ingestion.chunking import TextChunk, approximate_token_count, chunk_pages
from app.ingestion.extraction import PageText

PAGE_MARKER = re.compile(r"\bpage(\d+)\b")
PARAGRAPH_END = re.compile(r"Fin du paragraphe page\d+ \w+\.$")


def _paragraph(page: int, name: str, sentences: int) -> str:
    """`sentences` unique 6-token sentences, the last one marking the end of the paragraph."""
    body = [f"Phrase page{page} {name} numero{i} ici." for i in range(sentences - 1)]
    return " ".join([*body, f"Fin du paragraphe page{page} {name}."])


def _document(pages: int, paragraphs: int, sentences: int) -> list[PageText]:
    return [
        PageText(
            page_number=page,
            text="\n\n".join(_paragraph(page, f"p{j}", sentences) for j in range(paragraphs)),
        )
        for page in range(1, pages + 1)
    ]


def _overlap_words(previous: TextChunk, current: TextChunk) -> list[str]:
    """Longest run of words ending `previous` and starting `current`."""
    before, after = previous.content.split(), current.content.split()
    for size in range(min(len(before), len(after)), 0, -1):
        if before[-size:] == after[:size]:
            return after[:size]
    return []


@pytest.fixture
def long_document() -> list[PageText]:
    # 3 pages x 6 paragraphs x 20 sentences of 6 tokens = 120 tokens per paragraph.
    return _document(pages=3, paragraphs=6, sentences=20)


def test_approximate_token_count_counts_words_and_punctuation() -> None:
    assert approximate_token_count("Bonjour, le monde !") == 5
    assert approximate_token_count("   ") == 0


def test_no_text_gives_no_chunk() -> None:
    assert chunk_pages([]) == []
    assert chunk_pages([PageText(1, ""), PageText(2, "  \n ")]) == []


def test_short_text_is_a_single_chunk() -> None:
    (chunk,) = chunk_pages([PageText(4, "Un court texte.")])

    assert chunk == TextChunk(
        index=0, content="Un court texte.", page_start=4, page_end=4, token_count=4
    )


def test_chunks_never_exceed_chunk_size(long_document: list[PageText]) -> None:
    chunks = chunk_pages(long_document, chunk_size=500, chunk_overlap=50)

    assert len(chunks) > 1
    assert all(chunk.token_count <= 500 for chunk in chunks)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap_by_whole_sentences(long_document: list[PageText]) -> None:
    chunks = chunk_pages(long_document, chunk_size=500, chunk_overlap=50)

    for previous, current in itertools.pairwise(chunks):
        overlap = _overlap_words(previous, current)
        assert overlap, f"no overlap between chunks {previous.index} and {current.index}"
        assert approximate_token_count(" ".join(overlap)) <= 50
        # 6-token sentences: 8 whole sentences fit in 50 tokens.
        assert approximate_token_count(" ".join(overlap)) == 48
        assert overlap[0] == "Phrase"


def test_chunks_end_on_paragraph_boundaries_when_paragraphs_fit(
    long_document: list[PageText],
) -> None:
    chunks = chunk_pages(long_document, chunk_size=500, chunk_overlap=50)

    assert all(PARAGRAPH_END.search(chunk.content) for chunk in chunks)


def test_page_range_matches_the_text_of_each_chunk(long_document: list[PageText]) -> None:
    chunks = chunk_pages(long_document, chunk_size=500, chunk_overlap=50)

    for chunk in chunks:
        pages = {int(n) for n in PAGE_MARKER.findall(chunk.content)}
        assert (chunk.page_start, chunk.page_end) == (min(pages), max(pages))
    assert any(chunk.page_start < chunk.page_end for chunk in chunks)
    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 3


def test_every_sentence_is_kept(long_document: list[PageText]) -> None:
    chunks = chunk_pages(long_document, chunk_size=500, chunk_overlap=50)
    sentences = re.findall(r"[^.]+\.", " ".join(page.text for page in long_document))
    all_content = "\n".join(chunk.content for chunk in chunks)

    assert all(sentence.strip() in all_content for sentence in sentences)


def test_chunk_spanning_a_page_break_keeps_both_pages() -> None:
    (chunk,) = chunk_pages([PageText(1, "Fin de la page un."), PageText(2, "Début de la deux.")])

    assert chunk.content == "Fin de la page un.\n\nDébut de la deux."
    assert (chunk.page_start, chunk.page_end) == (1, 2)


def test_empty_pages_do_not_shift_page_numbers() -> None:
    chunks = chunk_pages(
        [PageText(1, ""), PageText(2, "Texte A."), PageText(3, ""), PageText(4, "Texte B.")],
        chunk_size=3,
        chunk_overlap=0,
    )

    assert [(c.content, c.page_start, c.page_end) for c in chunks] == [
        ("Texte A.", 2, 2),
        ("Texte B.", 4, 4),
    ]


def test_long_sentence_is_split_on_words() -> None:
    text = " ".join(f"mot{i}" for i in range(1200))

    chunks = chunk_pages([PageText(1, text)], chunk_size=500, chunk_overlap=50)

    assert len(chunks) == 3
    assert all(chunk.token_count <= 500 for chunk in chunks)
    assert chunks[0].content.startswith("mot0 ")
    assert chunks[-1].content.endswith(" mot1199")
    assert all(len(_overlap_words(a, b)) == 50 for a, b in itertools.pairwise(chunks))


def test_text_without_any_separator_is_split_anyway() -> None:
    text = "x." * 1000  # 2000 tokens, no whitespace at all

    chunks = chunk_pages([PageText(1, text)], chunk_size=500, chunk_overlap=50)

    assert all(chunk.token_count <= 500 for chunk in chunks)
    assert "".join(chunk.content for chunk in chunks) == text


def test_without_overlap_the_text_is_partitioned(long_document: list[PageText]) -> None:
    chunks = chunk_pages(long_document, chunk_size=200, chunk_overlap=0)

    chunk_words = [word for chunk in chunks for word in chunk.content.split()]
    assert chunk_words == " ".join(page.text for page in long_document).split()


def test_custom_token_counter_is_used(long_document: list[PageText]) -> None:
    chunks = chunk_pages(long_document, chunk_size=300, chunk_overlap=30, count_tokens=len)

    assert all(len(chunk.content) <= 300 for chunk in chunks)
    assert all(chunk.token_count == len(chunk.content) for chunk in chunks)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, 150), (100, -1)])
def test_invalid_parameters_are_rejected(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_pages([PageText(1, "Texte.")], chunk_size=size, chunk_overlap=overlap)
