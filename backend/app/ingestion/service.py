"""Ingestion orchestration: PDF bytes -> cleaned pages -> chunks -> embeddings -> database.

An upload is handled in two phases:
1. In the request: the PDF is parsed (cheap, and the user gets an immediate error for an
   invalid file), then a `Document` row is created with the status `processing`.
2. In a background task: the chunks are embedded (the slow part) and stored with the
   embeddings, then the document becomes `ready` - or `error` if anything failed.
"""

import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from sqlalchemy import Select, func, select, update
from sqlalchemy.orm import Session

from app.db.models import EMBEDDING_DIM, Chunk, Document, DocumentStatus
from app.embeddings.embedder import Embedder
from app.ingestion.chunking import TextChunk, chunk_pages
from app.ingestion.cleaning import clean_pages
from app.ingestion.extraction import extract_pages

logger = logging.getLogger(__name__)

SessionFactory = Callable[[], Session]

# Shown to the user (hence in French).
INDEXING_FAILED_MESSAGE = "L'indexation a échoué. Supprimez le document puis réessayez."
INDEXING_INTERRUPTED_MESSAGE = (
    "L'indexation a été interrompue par un redémarrage du serveur. "
    "Supprimez le document puis réessayez."
)


class EmptyDocumentError(ValueError):
    """Raised when a PDF contains no extractable text (e.g. a scanned document)."""


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    filename: str
    page_count: int
    chunks: list[TextChunk]


@dataclass(frozen=True, slots=True)
class DocumentSummary:
    document: Document
    chunk_count: int


def parse_pdf(filename: str, data: bytes, *, chunk_size: int, chunk_overlap: int) -> ParsedDocument:
    """Run the pure part of the pipeline (no database, no model)."""
    pages = clean_pages(extract_pages(data))
    chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise EmptyDocumentError(f"{filename}: no extractable text")
    return ParsedDocument(filename=filename, page_count=len(pages), chunks=chunks)


def create_documents(session: Session, parsed: Sequence[ParsedDocument]) -> list[Document]:
    """Register the documents as `processing`, in a single transaction, before indexing."""
    documents = [
        Document(filename=item.filename, pages=item.page_count, status=DocumentStatus.PROCESSING)
        for item in parsed
    ]
    session.add_all(documents)
    session.commit()
    return documents


def index_document(
    session_factory: SessionFactory,
    embedder: Embedder,
    document_id: uuid.UUID,
    chunks: Sequence[TextChunk],
) -> None:
    """Background task: embed and store the chunks, then mark the document ready or failed.

    Never raises for an indexing failure: the error is logged and recorded on the document,
    which would otherwise stay `processing` forever.
    """
    try:
        # Computed before opening the session: no connection is held during inference.
        vectors = _embed(embedder, [chunk.content for chunk in chunks])
        with session_factory() as session:
            document = session.get(Document, document_id)
            if document is None:
                logger.info("Document %s was deleted during indexing", document_id)
                return
            session.add_all(
                Chunk(
                    document_id=document_id,
                    chunk_index=chunk.index,
                    content=chunk.content,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    embedding=vector,
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            )
            document.status = DocumentStatus.READY
            document.error_message = None
            session.commit()
    except Exception:  # any failure must end up on the document, not only in the logs
        logger.exception("Indexing of document %s failed", document_id)
        with session_factory() as session:
            document = session.get(Document, document_id)
            if document is not None:
                document.status = DocumentStatus.ERROR
                document.error_message = INDEXING_FAILED_MESSAGE
                session.commit()
        return
    logger.info("Document %s indexed (%d chunks)", document_id, len(chunks))


def fail_interrupted_documents(session: Session) -> int:
    """Mark as failed the documents left `processing` by a previous run of the server.

    Background tasks live in the server process: at startup, none can still be running.
    (This assumes a single server process, which is how the app is deployed.)
    """
    failed = session.scalars(
        update(Document)
        .where(Document.status == DocumentStatus.PROCESSING)
        .values(status=DocumentStatus.ERROR, error_message=INDEXING_INTERRUPTED_MESSAGE)
        .returning(Document.id)
    ).all()
    session.commit()
    return len(failed)


def list_documents(session: Session) -> list[DocumentSummary]:
    rows = session.execute(
        _select_summaries().order_by(Document.uploaded_at.desc(), Document.filename)
    ).all()
    return [DocumentSummary(document=document, chunk_count=count) for document, count in rows]


def get_document(session: Session, document_id: uuid.UUID) -> DocumentSummary | None:
    row = session.execute(_select_summaries().where(Document.id == document_id)).one_or_none()
    if row is None:
        return None
    document, count = row
    return DocumentSummary(document=document, chunk_count=count)


def count_documents_by_status(
    session: Session, document_ids: Sequence[uuid.UUID] | None = None
) -> dict[DocumentStatus, int]:
    """Number of documents per status; statuses without any document are absent.

    `document_ids` restricts the count to these documents (None: all of them).
    """
    statement = select(Document.status, func.count()).group_by(Document.status)
    if document_ids is not None:
        statement = statement.where(Document.id.in_(document_ids))
    rows = session.execute(statement).all()
    return {status: count for status, count in rows}


def delete_document(session: Session, document_id: uuid.UUID) -> bool:
    """Delete a document and (via ON DELETE CASCADE) its chunks. False if it does not exist."""
    document = session.get(Document, document_id)
    if document is None:
        return False
    session.delete(document)
    session.commit()
    return True


def _select_summaries() -> Select[tuple[Document, int]]:
    chunk_count = (
        select(func.count(Chunk.id))
        .where(Chunk.document_id == Document.id)
        .correlate(Document)
        .scalar_subquery()
    )
    return select(Document, chunk_count)


def _embed(embedder: Embedder, texts: list[str]) -> list[list[float]]:
    vectors = embedder.embed_passages(texts)
    if len(vectors) != len(texts):
        raise RuntimeError(f"embedder returned {len(vectors)} vectors for {len(texts)} texts")
    if any(len(vector) != EMBEDDING_DIM for vector in vectors):
        raise RuntimeError(
            f"embedding dimension mismatch: the database expects {EMBEDDING_DIM}, "
            "check EMBEDDING_MODEL (changing it requires a migration and a re-indexing)"
        )
    return vectors
