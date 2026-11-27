"""Integration tests: run against the docker-compose postgres after `alembic upgrade head`."""

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import EMBEDDING_DIM, TEXT_SEARCH_CONFIG, Chunk, Document, DocumentStatus
from app.db.session import get_engine
from app.ingestion.service import (
    INDEXING_INTERRUPTED_MESSAGE,
    count_documents_by_status,
    fail_interrupted_documents,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def engine() -> Engine:
    return get_engine()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    """Session whose writes are rolled back at the end of each test."""
    with engine.connect() as connection:
        transaction = connection.begin()
        with Session(bind=connection, join_transaction_mode="create_savepoint") as db:
            yield db
        transaction.rollback()


def test_indexes_exist(engine: Engine) -> None:
    with engine.connect() as connection:
        rows = connection.execute(
            text("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'")
        ).all()
    indexes = {name: definition for name, definition in rows}

    assert "USING hnsw (embedding vector_cosine_ops)" in indexes["ix_chunks_embedding_hnsw"]
    assert "USING gin (content_tsv)" in indexes["ix_chunks_content_tsv_gin"]


def test_tables_have_expected_columns(engine: Engine) -> None:
    inspector = inspect(engine)

    document_columns = {c["name"] for c in inspector.get_columns("documents")}
    chunk_columns = {c["name"] for c in inspector.get_columns("chunks")}

    assert document_columns == {
        "id",
        "filename",
        "uploaded_at",
        "pages",
        "status",
        "error_message",
    }
    assert chunk_columns == {
        "id",
        "document_id",
        "chunk_index",
        "content",
        "page_start",
        "page_end",
        "embedding",
        "content_tsv",
    }


def test_conversation_tables_have_expected_columns(engine: Engine) -> None:
    inspector = inspect(engine)

    conversation_columns = {c["name"] for c in inspector.get_columns("conversations")}
    message_columns = {c["name"] for c in inspector.get_columns("messages")}
    message_indexes = {i["name"] for i in inspector.get_indexes("messages")}

    assert conversation_columns == {"id", "title", "created_at", "updated_at"}
    assert message_columns == {
        "id",
        "conversation_id",
        "role",
        "content",
        "search_query",
        "sources",
        "created_at",
    }
    assert "ix_messages_conversation_id_id" in message_indexes


def _make_document(session: Session) -> Document:
    document = Document(filename="rapport.pdf", pages=3)
    session.add(document)
    session.flush()
    return document


def test_chunk_roundtrip_with_tsvector_and_cosine_search(session: Session) -> None:
    document = _make_document(session)
    embedding = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    session.add(
        Chunk(
            document_id=document.id,
            chunk_index=0,
            content="Les chats dorment beaucoup",
            page_start=2,
            page_end=3,
            embedding=embedding,
        )
    )
    session.flush()

    full_text_hit = session.scalars(
        select(Chunk).where(
            Chunk.content_tsv.op("@@")(text(f"to_tsquery('{TEXT_SEARCH_CONFIG}', 'chats')"))
        )
    ).one()
    nearest = session.scalars(
        select(Chunk).order_by(Chunk.embedding.cosine_distance(embedding)).limit(1)
    ).one()

    assert full_text_hit.document_id == document.id
    assert (nearest.page_start, nearest.page_end) == (2, 3)


def test_tsvector_is_french_stemmed_and_unaccented(session: Session) -> None:
    document = _make_document(session)
    chunk = Chunk(
        document_id=document.id,
        chunk_index=0,
        content="Les préavis de démission sont fixés par le contrat",
        page_start=1,
        page_end=1,
        embedding=[0.1] * EMBEDDING_DIM,
    )
    session.add(chunk)
    session.flush()
    session.refresh(chunk)

    lexemes = set(
        session.scalars(
            text("SELECT unnest(tsvector_to_array(content_tsv)) FROM chunks WHERE id = :id"),
            {"id": chunk.id},
        )
    )

    # Accents stripped, then stemmed; French stop words dropped ("les" is not one: -> "le").
    assert lexemes == {"le", "preav", "demiss", "fix", "contrat"}


def test_chunks_are_deleted_with_their_document(session: Session) -> None:
    document = _make_document(session)
    session.add(
        Chunk(
            document_id=document.id,
            chunk_index=0,
            content="x",
            page_start=1,
            page_end=1,
            embedding=[0.1] * EMBEDDING_DIM,
        )
    )
    session.flush()

    session.execute(text("DELETE FROM documents WHERE id = :id"), {"id": document.id})

    remaining = session.scalars(select(Chunk).where(Chunk.document_id == document.id)).all()
    assert remaining == []


def test_page_range_is_enforced(session: Session) -> None:
    document = _make_document(session)
    session.add(
        Chunk(
            document_id=document.id,
            chunk_index=0,
            content="x",
            page_start=3,
            page_end=2,
            embedding=[0.1] * EMBEDDING_DIM,
        )
    )

    with pytest.raises(IntegrityError):
        session.flush()


def test_unknown_document_is_rejected(session: Session) -> None:
    session.add(
        Chunk(
            document_id=uuid.uuid4(),
            chunk_index=0,
            content="x",
            page_start=1,
            page_end=1,
            embedding=[0.1] * EMBEDDING_DIM,
        )
    )

    with pytest.raises(IntegrityError):
        session.flush()


def test_new_documents_are_processing_and_status_is_constrained(session: Session) -> None:
    document = _make_document(session)
    session.refresh(document)
    assert document.status == DocumentStatus.PROCESSING

    with pytest.raises(IntegrityError):
        session.execute(
            text("UPDATE documents SET status = 'done' WHERE id = :id"), {"id": document.id}
        )


def test_interrupted_documents_are_marked_as_failed(session: Session) -> None:
    interrupted = _make_document(session)
    ready = Document(filename="ok.pdf", pages=1, status=DocumentStatus.READY)
    session.add(ready)
    session.flush()

    assert fail_interrupted_documents(session) >= 1

    session.refresh(interrupted)
    session.refresh(ready)
    assert interrupted.status == DocumentStatus.ERROR
    assert interrupted.error_message == INDEXING_INTERRUPTED_MESSAGE
    assert ready.status == DocumentStatus.READY


def test_count_documents_by_status(session: Session) -> None:
    before = count_documents_by_status(session)
    session.add_all(
        [
            Document(filename="a.pdf", pages=1, status=DocumentStatus.READY),
            Document(filename="b.pdf", pages=1, status=DocumentStatus.READY),
            Document(filename="c.pdf", pages=1, status=DocumentStatus.PROCESSING),
        ]
    )
    session.flush()

    after = count_documents_by_status(session)

    assert after[DocumentStatus.READY] == before.get(DocumentStatus.READY, 0) + 2
    assert after[DocumentStatus.PROCESSING] == before.get(DocumentStatus.PROCESSING, 0) + 1
    assert all(isinstance(status, DocumentStatus) for status in after)
