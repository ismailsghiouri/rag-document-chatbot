"""Integration tests: the retrieval SQL against the docker-compose postgres (alembic head)."""

import math
import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.models import EMBEDDING_DIM, Chunk, Document, DocumentStatus
from app.db.session import get_engine
from app.retrieval.fulltext import build_tsquery, fulltext_search
from app.retrieval.vector import vector_search

pytestmark = pytest.mark.integration


@pytest.fixture
def session() -> Iterator[Session]:
    """Session whose writes are rolled back at the end of each test."""
    with get_engine().connect() as connection:
        transaction = connection.begin()
        with Session(bind=connection, join_transaction_mode="create_savepoint") as db:
            yield db
        transaction.rollback()


def _direction(angle: float) -> list[float]:
    """A unit vector in the plane of the first two axes."""
    return [math.cos(angle), math.sin(angle)] + [0.0] * (EMBEDDING_DIM - 2)


def _add_document(
    session: Session,
    filename: str,
    chunks: list[tuple[str, float, int]],
    status: DocumentStatus = DocumentStatus.READY,
) -> tuple[uuid.UUID, list[int]]:
    """Store a document with chunks given as (content, embedding angle, page)."""
    document = Document(filename=filename, pages=10, status=status)
    session.add(document)
    session.flush()
    rows = [
        Chunk(
            document_id=document.id,
            chunk_index=index,
            content=content,
            page_start=page,
            page_end=page,
            embedding=_direction(angle),
        )
        for index, (content, angle, page) in enumerate(chunks)
    ]
    session.add_all(rows)
    session.flush()
    return document.id, [row.id for row in rows]


def test_vector_search_orders_by_cosine_similarity(session: Session) -> None:
    document_id, (far, near, middle) = _add_document(
        session,
        "contrat.pdf",
        [("loin", 1.5, 1), ("proche", 0.1, 4), ("milieu", 0.8, 7)],
    )

    hits = [
        h
        for h in vector_search(session, _direction(0.0), limit=1000)
        if h.document_id == document_id
    ]

    assert [h.chunk_id for h in hits] == [near, middle, far]
    assert hits[0].score == pytest.approx(math.cos(0.1), abs=1e-5)
    assert (hits[0].filename, hits[0].page_start, hits[0].page_end) == ("contrat.pdf", 4, 4)


def test_vector_search_respects_the_limit(session: Session) -> None:
    _add_document(session, "a.pdf", [(f"c{i}", i / 100, 1) for i in range(5)])

    assert len(vector_search(session, _direction(0.0), limit=3)) == 3


def test_searches_ignore_documents_not_ready(session: Session) -> None:
    pending_id, _ = _add_document(
        session, "en_cours.pdf", [("préavis de démission", 0.0, 1)], DocumentStatus.PROCESSING
    )
    failed_id, _ = _add_document(
        session, "echec.pdf", [("préavis de démission", 0.0, 1)], DocumentStatus.ERROR
    )

    vector_hits = vector_search(session, _direction(0.0), limit=1000)
    fulltext_hits = fulltext_search(session, build_tsquery("préavis"), limit=1000).candidates

    hidden = {pending_id, failed_id}
    assert not [h for h in vector_hits if h.document_id in hidden]
    assert not [h for h in fulltext_hits if h.document_id in hidden]


def test_searches_can_be_restricted_to_some_documents(session: Session) -> None:
    # Many close chunks in another document: an HNSW scan without iterative search would
    # return only these (its `ef_search` nearest), and filtering them would leave nothing.
    other_id, _ = _add_document(
        session, "autre.pdf", [(f"préavis {i}", i / 1000, 1) for i in range(100)]
    )
    selected_id, (far, near) = _add_document(
        session, "contrat.pdf", [("préavis lointain", 1.4, 2), ("préavis proche", 1.0, 5)]
    )
    # On so few rows, the planner would read the selected chunks (table or btree) and sort
    # them, which is exact: leave it only the HNSW index scan, the case under test.
    for setting in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
        session.execute(text(f"SET LOCAL {setting} = off"))

    vector_hits = vector_search(session, _direction(0.0), limit=10, document_ids=[selected_id])
    fulltext = fulltext_search(
        session, build_tsquery("préavis"), limit=1000, document_ids=[selected_id]
    )

    assert [h.chunk_id for h in vector_hits] == [near, far]
    assert {h.chunk_id for h in fulltext.candidates} == {near, far}
    # Without a filter, the other document's chunks come first.
    unfiltered = vector_search(session, _direction(0.0), limit=10)
    assert {h.document_id for h in unfiltered} == {other_id}


def test_fulltext_matches_any_word_unaccented_and_stemmed(session: Session) -> None:
    document_id, (both, plural, unrelated) = _add_document(
        session,
        "contrat.pdf",
        [
            ("La durée du préavis est de deux mois.", 0.0, 2),
            ("Les PREAVIS sont notifiés par écrit.", 0.0, 3),
            ("Le salaire est versé chaque mois.", 0.0, 5),
        ],
    )

    matches = fulltext_search(session, build_tsquery("Quelle durée de préavis ?"), limit=1000)
    hits = [h for h in matches.candidates if h.document_id == document_id]

    # "préavis" matches "PREAVIS" (case, accent); OR: one word is enough; both words rank first.
    assert [h.chunk_id for h in hits] == [both, plural]
    assert hits[0].score > hits[1].score > 0
    assert (hits[1].filename, hits[1].page_start) == ("contrat.pdf", 3)
    assert unrelated not in {h.chunk_id for h in hits}
    # As PostgreSQL ran it: unaccented, stemmed, stop words ("de") removed.
    assert matches.query == "'dure' | 'preav'"


def test_fulltext_without_searchable_word_returns_nothing(session: Session) -> None:
    _add_document(session, "a.pdf", [("le la les de du", 0.0, 1)])

    # Only French stop words: PostgreSQL drops them all.
    empty = fulltext_search(session, build_tsquery("le la les de du"), limit=10)

    assert (empty.query, empty.candidates) == ("", [])
    assert fulltext_search(session, "", limit=10).candidates == []


def test_fulltext_respects_the_limit(session: Session) -> None:
    _add_document(session, "a.pdf", [(f"clause numéro {i}", 0.0, 1) for i in range(5)])

    assert len(fulltext_search(session, build_tsquery("clause"), limit=2).candidates) == 2
