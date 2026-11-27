"""Conversations: their messages, and the history used to rewrite follow-up questions.

An exchange (the question and its answer) is saved in a single transaction once the answer
is complete: an interrupted answer leaves no unanswered question in the history.
"""

import uuid
from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Conversation, Message, MessageRole
from app.rag.citations import Source, make_excerpt
from app.rag.rewrite import HistoryMessage

TITLE_MAX_LENGTH = 80


def make_title(question: str) -> str:
    """The first question, on one line and shortened, names the conversation."""
    return make_excerpt(question, TITLE_MAX_LENGTH)


def source_to_json(source: Source) -> dict[str, object]:
    """A source as stored in `messages.sources` (JSONB), with the fields of the API."""
    return {
        "number": source.number,
        "chunk_id": source.chunk_id,
        "document_id": str(source.document_id),
        "filename": source.filename,
        "page_start": source.page_start,
        "page_end": source.page_end,
        "excerpt": source.excerpt,
        "cited": source.cited,
    }


def create_conversation(session: Session) -> Conversation:
    conversation = Conversation()
    session.add(conversation)
    session.commit()
    session.refresh(conversation)
    return conversation


def list_conversations(session: Session) -> list[Conversation]:
    """Most recently active first."""
    return list(
        session.scalars(
            select(Conversation).order_by(Conversation.updated_at.desc(), Conversation.id)
        )
    )


def get_conversation(session: Session, conversation_id: uuid.UUID) -> Conversation | None:
    """The conversation with its messages loaded, in order."""
    return session.scalars(
        select(Conversation)
        .where(Conversation.id == conversation_id)
        .options(selectinload(Conversation.messages))
    ).one_or_none()


def conversation_exists(session: Session, conversation_id: uuid.UUID) -> bool:
    return session.get(Conversation, conversation_id) is not None


def delete_conversation(session: Session, conversation_id: uuid.UUID) -> bool:
    """Delete a conversation and (via ON DELETE CASCADE) its messages. False if not found."""
    conversation = session.get(Conversation, conversation_id)
    if conversation is None:
        return False
    session.delete(conversation)
    session.commit()
    return True


def load_history(
    session: Session, conversation_id: uuid.UUID, *, limit: int
) -> list[HistoryMessage]:
    """The `limit` latest messages of the conversation, oldest first."""
    if limit <= 0:
        return []
    latest = session.scalars(
        select(Message)
        .where(Message.conversation_id == conversation_id)
        .order_by(Message.id.desc())
        .limit(limit)
    ).all()
    return [HistoryMessage(role=m.role, content=m.content) for m in reversed(latest)]


def save_exchange(
    session: Session,
    conversation_id: uuid.UUID,
    *,
    question: str,
    search_query: str,
    answer: str,
    sources: Sequence[Source],
) -> bool:
    """Append a question and its answer to the conversation. False if it no longer exists
    (deleted while the answer was being generated)."""
    conversation = session.get(Conversation, conversation_id, with_for_update=True)
    if conversation is None:
        return False
    if conversation.title is None:
        conversation.title = make_title(question)
    conversation.updated_at = func.now()
    session.add(
        Message(
            conversation_id=conversation_id,
            role=MessageRole.USER,
            content=question,
            search_query=search_query,
        )
    )
    # Flushed first so that the question gets the smaller id: ids order the messages.
    session.flush()
    session.add(
        Message(
            conversation_id=conversation_id,
            role=MessageRole.ASSISTANT,
            content=answer,
            sources=[source_to_json(source) for source in sources],
        )
    )
    session.commit()
    return True
