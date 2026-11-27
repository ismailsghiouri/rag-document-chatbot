"""Objects passed between the retrieval steps. Each one keeps the chunk's document and pages."""

import uuid
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Candidate:
    """A chunk returned by one retriever, with that retriever's score (higher is better)."""

    chunk_id: int
    document_id: uuid.UUID
    filename: str
    content: str
    page_start: int
    page_end: int
    score: float


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk after fusion, with the scores explaining its position.

    Ranks are 1-indexed; a rank and its score are None when the chunk was not returned by
    that retriever.
    """

    chunk_id: int
    document_id: uuid.UUID
    filename: str
    content: str
    page_start: int
    page_end: int
    vector_rank: int | None
    # Cosine similarity, in [-1, 1].
    vector_similarity: float | None
    fulltext_rank: int | None
    # ts_rank: only comparable between chunks matched by the same query.
    fulltext_score: float | None
    rrf_score: float
    # Set only when the chunk went through the cross-encoder.
    rerank_score: float | None = None
