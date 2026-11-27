"""SQLAlchemy ORM models. The Alembic migrations are the source of truth for the schema."""

import uuid
from datetime import datetime
from enum import StrEnum

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    Identity,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Must match the output size of EMBEDDING_MODEL. Changing the model requires a new
# migration altering `chunks.embedding` and a full re-indexing of the documents.
EMBEDDING_DIM = 384

# Copy of 'french' (French stop words and stemming) that also strips accents; created by
# migration 0003. Queries must use the same configuration to match the indexed lexemes.
TEXT_SEARCH_CONFIG = "french_unaccent"


class Base(DeclarativeBase):
    pass


class DocumentStatus(StrEnum):
    # Uploaded, chunks being embedded and stored in the background.
    PROCESSING = "processing"
    # All chunks stored: the document can be searched.
    READY = "ready"
    # Indexing failed; `error_message` says why (shown to the user).
    ERROR = "error"


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("pages >= 0", name="ck_documents_pages_non_negative"),
        CheckConstraint("status IN ('processing', 'ready', 'error')", name="ck_documents_status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=func.gen_random_uuid())
    filename: Mapped[str] = mapped_column(Text, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    pages: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[DocumentStatus] = mapped_column(
        # Stored as VARCHAR (values, not names); the CHECK constraint lives in __table_args__.
        Enum(
            DocumentStatus,
            native_enum=False,
            create_constraint=False,
            length=16,
            values_callable=lambda statuses: [s.value for s in statuses],
        ),
        nullable=False,
        server_default=DocumentStatus.PROCESSING.value,
    )
    error_message: Mapped[str | None] = mapped_column(Text)

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunks_document_id_chunk_index"),
        CheckConstraint("page_start >= 1", name="ck_chunks_page_start_positive"),
        CheckConstraint("page_end >= page_start", name="ck_chunks_page_range"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_chunks_content_tsv_gin", "content_tsv", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # 1-indexed pages as displayed to the user; a chunk may span a page boundary.
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    content_tsv: Mapped[str] = mapped_column(
        TSVECTOR,
        Computed(text(f"to_tsvector('{TEXT_SEARCH_CONFIG}', content)"), persisted=True),
    )

    document: Mapped[Document] = relationship(back_populates="chunks")


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, server_default=func.gen_random_uuid())
    # Null until the first question, which then gives the conversation its title.
    title: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # Bumped by each exchange: conversations are listed most recently active first.
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Message.id",
    )


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'assistant')", name="ck_messages_role"),
        Index("ix_messages_conversation_id_id", "conversation_id", "id"),
    )

    # Increasing in insertion order: the order of the messages in their conversation.
    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[MessageRole] = mapped_column(
        # Stored as VARCHAR (values, not names); the CHECK constraint lives in __table_args__.
        Enum(
            MessageRole,
            native_enum=False,
            create_constraint=False,
            length=16,
            values_callable=lambda roles: [r.value for r in roles],
        ),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # User messages: the standalone question actually searched (rewritten from the history).
    search_query: Mapped[str | None] = mapped_column(Text)
    # Assistant messages: the sources of the answer (document, pages, excerpt), copied so
    # that the answer stays traceable even after its documents are deleted.
    sources: Mapped[list[dict[str, object]] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
