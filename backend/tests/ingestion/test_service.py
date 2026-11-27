import uuid
from collections.abc import Sequence
from types import TracebackType
from typing import cast

import pytest
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document, DocumentStatus
from app.ingestion.service import (
    INDEXING_FAILED_MESSAGE,
    EmptyDocumentError,
    create_documents,
    index_document,
    parse_pdf,
)
from tests.fakes import FakeEmbedder
from tests.pdf_utils import make_pdf


class RecordingSession:
    """Stands in for a SQLAlchemy session: records added objects and commits."""

    def __init__(self, documents: Sequence[Document] = ()) -> None:
        self.documents = {document.id: document for document in documents}
        self.added: list[object] = []
        self.commits = 0
        self.fail_on_commit = False

    def __enter__(self) -> "RecordingSession":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        # Like a real session: whatever was not committed is discarded.
        if exc_type is not None:
            self.added.clear()

    def get(self, model: type[Document], ident: uuid.UUID) -> Document | None:
        return self.documents.get(ident)

    def add_all(self, instances: Sequence[object]) -> None:
        self.added.extend(instances)

    def commit(self) -> None:
        if self.fail_on_commit:
            self.fail_on_commit = False
            raise RuntimeError("database unavailable")
        self.commits += 1

    def factory(self) -> Session:
        return cast(Session, self)


def test_parse_pdf_runs_extraction_cleaning_and_chunking(sample_pdf: bytes) -> None:
    parsed = parse_pdf("rapport.pdf", sample_pdf, chunk_size=500, chunk_overlap=50)

    assert parsed.filename == "rapport.pdf"
    assert parsed.page_count == 3
    (chunk,) = parsed.chunks  # the sample is short enough for one chunk
    assert (chunk.page_start, chunk.page_end) == (1, 3)
    assert "Rapport annuel" not in chunk.content
    assert "l'information financière" in chunk.content


def test_parse_pdf_keeps_pages_with_small_chunks(sample_pdf: bytes) -> None:
    parsed = parse_pdf("rapport.pdf", sample_pdf, chunk_size=30, chunk_overlap=5)

    assert len(parsed.chunks) > 1
    for fact, page in (("gestion documentaire", 1), ("12,4 millions", 2), ("Lyon", 3)):
        chunks = [c for c in parsed.chunks if fact in c.content]
        assert chunks, fact
        assert all(c.page_start <= page <= c.page_end for c in chunks), fact


def test_parse_pdf_rejects_documents_without_text() -> None:
    with pytest.raises(EmptyDocumentError):
        parse_pdf("scan.pdf", make_pdf([[], []]), chunk_size=500, chunk_overlap=50)


def test_create_documents_registers_processing_documents_in_one_transaction(
    sample_pdf: bytes,
) -> None:
    parsed = [
        parse_pdf(name, sample_pdf, chunk_size=500, chunk_overlap=50) for name in ("a.pdf", "b.pdf")
    ]
    session = RecordingSession()

    documents = create_documents(cast(Session, session), parsed)

    assert session.commits == 1
    assert session.added == documents
    assert [(d.filename, d.pages, d.status) for d in documents] == [
        ("a.pdf", 3, DocumentStatus.PROCESSING),
        ("b.pdf", 3, DocumentStatus.PROCESSING),
    ]


def _processing_document() -> Document:
    return Document(id=uuid.uuid4(), filename="a.pdf", pages=3, status=DocumentStatus.PROCESSING)


def test_index_document_stores_chunks_with_pages_and_marks_ready(
    sample_pdf: bytes, fake_embedder: FakeEmbedder
) -> None:
    chunks = parse_pdf("a.pdf", sample_pdf, chunk_size=30, chunk_overlap=5).chunks
    document = _processing_document()
    session = RecordingSession([document])

    index_document(session.factory, fake_embedder, document.id, chunks)

    assert fake_embedder.calls == [[c.content for c in chunks]]  # one batched call
    assert session.commits == 1
    assert document.status == DocumentStatus.READY
    assert document.error_message is None
    stored = cast(list[Chunk], session.added)
    assert all(c.document_id == document.id for c in stored)
    assert [(c.chunk_index, c.page_start, c.page_end, c.content) for c in stored] == [
        (c.index, c.page_start, c.page_end, c.content) for c in chunks
    ]
    # Vectors are assigned to the chunks in order.
    assert [c.embedding[0] for c in stored] == [float(i + 1) for i in range(len(chunks))]


class WrongDimensionEmbedder(FakeEmbedder):
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] * 3 for _ in texts]


class BrokenEmbedder(FakeEmbedder):
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        raise RuntimeError("out of memory")


@pytest.mark.parametrize("embedder", [WrongDimensionEmbedder(), BrokenEmbedder()])
def test_index_document_marks_error_when_embedding_fails(
    sample_pdf: bytes, embedder: FakeEmbedder
) -> None:
    chunks = parse_pdf("a.pdf", sample_pdf, chunk_size=500, chunk_overlap=50).chunks
    document = _processing_document()
    session = RecordingSession([document])

    index_document(session.factory, embedder, document.id, chunks)

    assert document.status == DocumentStatus.ERROR
    assert document.error_message == INDEXING_FAILED_MESSAGE
    assert session.added == []


def test_index_document_marks_error_when_storing_fails(
    sample_pdf: bytes, fake_embedder: FakeEmbedder
) -> None:
    chunks = parse_pdf("a.pdf", sample_pdf, chunk_size=500, chunk_overlap=50).chunks
    document = _processing_document()
    session = RecordingSession([document])
    session.fail_on_commit = True

    index_document(session.factory, fake_embedder, document.id, chunks)

    assert document.status == DocumentStatus.ERROR
    assert session.added == []  # the chunks were not committed
    assert session.commits == 1  # the error status was


def test_index_document_ignores_a_document_deleted_meanwhile(
    sample_pdf: bytes, fake_embedder: FakeEmbedder
) -> None:
    chunks = parse_pdf("a.pdf", sample_pdf, chunk_size=500, chunk_overlap=50).chunks
    session = RecordingSession()

    index_document(session.factory, fake_embedder, uuid.uuid4(), chunks)

    assert session.added == []
    assert session.commits == 0
