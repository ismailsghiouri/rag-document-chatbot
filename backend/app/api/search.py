"""Debugging endpoint: run the hybrid search alone and show how each chunk was ranked."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.dependencies import get_embedder, get_reranker
from app.core.config import Settings, get_settings
from app.db.session import get_session
from app.embeddings.embedder import Embedder
from app.retrieval.reranker import Reranker
from app.retrieval.service import PostgresChunkIndex, SearchParams, hybrid_search
from app.retrieval.types import RetrievedChunk

router = APIRouter(prefix="/search", tags=["search"])

MAX_QUERY_LENGTH = 1000


class SearchScores(BaseModel):
    # 1-indexed ranks; a rank and its score are null when that retriever missed the chunk.
    vector_rank: int | None
    vector_similarity: float | None
    fulltext_rank: int | None
    fulltext_score: float | None
    rrf: float
    # Null unless the reranker is enabled.
    rerank: float | None


class SearchHit(BaseModel):
    chunk_id: int
    document_id: uuid.UUID
    filename: str
    page_start: int
    page_end: int
    content: str
    scores: SearchScores

    @classmethod
    def from_chunk(cls, chunk: RetrievedChunk) -> "SearchHit":
        return cls(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            content=chunk.content,
            scores=SearchScores(
                vector_rank=chunk.vector_rank,
                vector_similarity=chunk.vector_similarity,
                fulltext_rank=chunk.fulltext_rank,
                fulltext_score=chunk.fulltext_score,
                rrf=chunk.rrf_score,
                rerank=chunk.rerank_score,
            ),
        )


class SearchResponse(BaseModel):
    query: str
    # The full-text query as PostgreSQL ran it: unaccented, stemmed, without stop words.
    fulltext_query: str
    vector_candidates: int
    fulltext_candidates: int
    reranked: bool
    results: list[SearchHit]


@router.get("")
def search(
    q: Annotated[str, Query(min_length=1, max_length=MAX_QUERY_LENGTH, description="La question")],
    session: Annotated[Session, Depends(get_session)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    reranker: Annotated[Reranker | None, Depends(get_reranker)],
    settings: Annotated[Settings, Depends(get_settings)],
    document_id: Annotated[
        list[uuid.UUID] | None,
        Query(description="Restreindre la recherche à ces documents (paramètre répétable)"),
    ] = None,
) -> SearchResponse:
    if not q.strip():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail="La question est vide.")
    result = hybrid_search(
        q,
        index=PostgresChunkIndex(session),
        embedder=embedder,
        reranker=reranker,
        params=SearchParams.from_settings(settings),
        document_ids=document_id,
    )
    return SearchResponse(
        query=result.query,
        fulltext_query=result.fulltext_query,
        vector_candidates=result.vector_candidates,
        fulltext_candidates=result.fulltext_candidates,
        reranked=result.reranked,
        results=[SearchHit.from_chunk(chunk) for chunk in result.chunks],
    )
