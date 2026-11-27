import uuid

from app.retrieval.types import Candidate, RetrievedChunk

DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000001")


def candidate(chunk_id: int, score: float = 0.5, *, content: str | None = None) -> Candidate:
    """A candidate on page `chunk_id` of `doc.pdf`, so each chunk's pages are distinct."""
    return Candidate(
        chunk_id=chunk_id,
        document_id=DOCUMENT_ID,
        filename="doc.pdf",
        content=content if content is not None else f"chunk {chunk_id}",
        page_start=chunk_id,
        page_end=chunk_id + 1,
        score=score,
    )


def retrieved(chunk_id: int, rrf_score: float = 0.01, *, content: str = "") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=DOCUMENT_ID,
        filename="doc.pdf",
        content=content,
        page_start=1,
        page_end=1,
        vector_rank=None,
        vector_similarity=None,
        fulltext_rank=None,
        fulltext_score=None,
        rrf_score=rrf_score,
    )
