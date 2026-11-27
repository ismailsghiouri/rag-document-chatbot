"""Semantic search: nearest chunks by cosine distance (pgvector, HNSW index)."""

import uuid
from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document, DocumentStatus
from app.retrieval.types import Candidate

# An HNSW index scan returns at most `hnsw.ef_search` rows (pgvector's default: 40), whatever
# the LIMIT: it is raised to the limit when needed. 1000 is pgvector's maximum.
_DEFAULT_EF_SEARCH = 40
_MAX_EF_SEARCH = 1000


def vector_search(
    session: Session,
    query_embedding: Sequence[float],
    *,
    limit: int,
    document_ids: Sequence[uuid.UUID] | None = None,
) -> list[Candidate]:
    """The `limit` chunks of ready documents closest to the query, most similar first.

    `document_ids` restricts the search to these documents (None: all of them). The
    embeddings are normalized, so the cosine similarity reported is 1 - cosine distance.
    """
    ef_search = min(max(limit, _DEFAULT_EF_SEARCH), _MAX_EF_SEARCH)
    # Transaction-local (like SET LOCAL, which cannot take a bind parameter).
    session.execute(select(func.set_config("hnsw.ef_search", str(ef_search), True)))
    if document_ids is not None:
        # The HNSW scan returns its `ef_search` nearest chunks *before* the WHERE clause:
        # restricted to a few documents, most would be filtered out, leaving fewer than
        # `limit` (or none). An iterative scan (pgvector >= 0.8) keeps searching the graph
        # until `limit` rows pass the filter, in exact distance order.
        session.execute(select(func.set_config("hnsw.iterative_scan", "strict_order", True)))

    # Ordering by the bare distance expression is what lets the planner use the HNSW index.
    distance = Chunk.embedding.cosine_distance(list(query_embedding))
    statement = (
        select(
            Chunk.id,
            Chunk.document_id,
            Document.filename,
            Chunk.content,
            Chunk.page_start,
            Chunk.page_end,
            distance.label("distance"),
        )
        .join(Document, Chunk.document_id == Document.id)
        .where(Document.status == DocumentStatus.READY)
        .order_by(distance)
        .limit(limit)
    )
    if document_ids is not None:
        statement = statement.where(Chunk.document_id.in_(document_ids))
    rows = session.execute(statement).all()
    return [
        Candidate(
            chunk_id=row.id,
            document_id=row.document_id,
            filename=row.filename,
            content=row.content,
            page_start=row.page_start,
            page_end=row.page_end,
            score=1.0 - float(row.distance),
        )
        for row in rows
    ]
