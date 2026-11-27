"""Hybrid search: vector + full-text retrieval, fused by RRF, optionally reranked.

    question ─┬─ embed_query ── vector top k (cosine) ──┐
              └─ build_tsquery ─ full-text top k (ts_rank) ┴─ RRF ─ [rerank top N] ─ top k

The database access goes through `ChunkIndex`, so the orchestration is tested with fakes.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.embeddings.embedder import Embedder
from app.retrieval.fulltext import FullTextMatches, build_tsquery, fulltext_search
from app.retrieval.fusion import fuse
from app.retrieval.reranker import Reranker, rerank
from app.retrieval.types import Candidate, RetrievedChunk
from app.retrieval.vector import vector_search

# The documents to search, or None for all of them.
DocumentFilter = Sequence[uuid.UUID] | None


class ChunkIndex(Protocol):
    def vector_search(
        self, query_embedding: Sequence[float], *, limit: int, document_ids: DocumentFilter
    ) -> list[Candidate]: ...

    def fulltext_search(
        self, expression: str, *, limit: int, document_ids: DocumentFilter
    ) -> FullTextMatches: ...


class PostgresChunkIndex:
    def __init__(self, session: Session) -> None:
        self._session = session

    def vector_search(
        self, query_embedding: Sequence[float], *, limit: int, document_ids: DocumentFilter
    ) -> list[Candidate]:
        return vector_search(self._session, query_embedding, limit=limit, document_ids=document_ids)

    def fulltext_search(
        self, expression: str, *, limit: int, document_ids: DocumentFilter
    ) -> FullTextMatches:
        return fulltext_search(self._session, expression, limit=limit, document_ids=document_ids)


@dataclass(frozen=True, slots=True)
class SearchParams:
    vector_top_k: int = 20
    fulltext_top_k: int = 20
    rrf_k: int = 60
    top_k: int = 5
    rerank_candidates: int = 20

    @classmethod
    def from_settings(cls, settings: Settings) -> "SearchParams":
        return cls(
            vector_top_k=settings.vector_top_k,
            fulltext_top_k=settings.fulltext_top_k,
            rrf_k=settings.rrf_k,
            top_k=settings.retrieval_top_k,
            rerank_candidates=settings.rerank_candidates,
        )


@dataclass(frozen=True, slots=True)
class SearchResult:
    query: str
    # The full-text query as PostgreSQL ran it ("" when the question had no searchable word).
    fulltext_query: str
    vector_candidates: int
    fulltext_candidates: int
    reranked: bool
    chunks: list[RetrievedChunk]


def hybrid_search(
    question: str,
    *,
    index: ChunkIndex,
    embedder: Embedder,
    reranker: Reranker | None,
    params: SearchParams,
    document_ids: DocumentFilter = None,
) -> SearchResult:
    """The `params.top_k` chunks most relevant to the question, best first.

    `document_ids` restricts both retrievers to these documents (None: all of them).
    """
    question = question.strip()
    vector_hits = index.vector_search(
        embedder.embed_query(question), limit=params.vector_top_k, document_ids=document_ids
    )
    fulltext = index.fulltext_search(
        build_tsquery(question), limit=params.fulltext_top_k, document_ids=document_ids
    )
    fused = fuse(vector_hits, fulltext.candidates, k=params.rrf_k)

    if reranker is not None and fused:
        # Reranking only the final top k would merely reorder it: the cross-encoder looks
        # further down the fused list to bring up chunks that RRF ranked too low.
        chunks = rerank(question, fused[: params.rerank_candidates], reranker)
    else:
        chunks = fused

    return SearchResult(
        query=question,
        fulltext_query=fulltext.query,
        vector_candidates=len(vector_hits),
        fulltext_candidates=len(fulltext.candidates),
        reranked=reranker is not None,
        chunks=chunks[: params.top_k],
    )
