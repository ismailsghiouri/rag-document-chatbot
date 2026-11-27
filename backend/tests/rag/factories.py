import uuid

from app.retrieval.types import RetrievedChunk

DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000002")


def chunk(
    chunk_id: int,
    content: str,
    *,
    filename: str = "contrat.pdf",
    page_start: int = 1,
    page_end: int | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=DOCUMENT_ID,
        filename=filename,
        content=content,
        page_start=page_start,
        page_end=page_end if page_end is not None else page_start,
        vector_rank=1,
        vector_similarity=0.8,
        fulltext_rank=None,
        fulltext_score=None,
        rrf_score=1 / 61,
    )
