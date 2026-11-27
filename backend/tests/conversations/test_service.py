"""Conversation storage. Pure helpers are unit-tested; the rest runs against the
docker-compose postgres (alembic head)."""

import uuid
from collections.abc import Iterator

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.conversations.service import (
    TITLE_MAX_LENGTH,
    conversation_exists,
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
    load_history,
    make_title,
    save_exchange,
    source_to_json,
)
from app.db.models import Conversation, Message, MessageRole
from app.db.session import get_engine
from app.rag.citations import Source
from app.rag.rewrite import HistoryMessage

DOCUMENT_ID = uuid.UUID("00000000-0000-0000-0000-000000000003")
SOURCE = Source(
    number=1,
    chunk_id=42,
    document_id=DOCUMENT_ID,
    filename="tarifs.pdf",
    page_start=3,
    page_end=4,
    excerpt="L'abonnement Pro coûte 20 €.",
    cited=True,
)


def test_title_is_the_question_on_one_line_and_shortened() -> None:
    assert make_title("Quel est\n le prix ?") == "Quel est le prix ?"
    assert len(make_title("mot " * 100)) <= TITLE_MAX_LENGTH


def test_source_json_keeps_the_document_and_pages() -> None:
    assert source_to_json(SOURCE) == {
        "number": 1,
        "chunk_id": 42,
        "document_id": str(DOCUMENT_ID),
        "filename": "tarifs.pdf",
        "page_start": 3,
        "page_end": 4,
        "excerpt": "L'abonnement Pro coûte 20 €.",
        "cited": True,
    }


@pytest.fixture
def session() -> Iterator[Session]:
    """Session whose writes (commits included) are rolled back at the end of each test."""
    with get_engine().connect() as connection:
        transaction = connection.begin()
        with Session(bind=connection, join_transaction_mode="create_savepoint") as db:
            yield db
        transaction.rollback()


def _save(session: Session, conversation_id: uuid.UUID, question: str, answer: str) -> None:
    assert save_exchange(
        session,
        conversation_id,
        question=question,
        search_query=f"{question} (autonome)",
        answer=answer,
        sources=[SOURCE],
    )


@pytest.mark.integration
def test_an_exchange_is_saved_in_order_and_titles_the_conversation(session: Session) -> None:
    conversation = create_conversation(session)
    assert conversation.title is None

    _save(session, conversation.id, "Quel est le prix ?", "20 € [1].")
    _save(session, conversation.id, "et son engagement ?", "Un an [1].")

    stored = get_conversation(session, conversation.id)
    assert stored is not None
    # The first question names the conversation; later ones do not rename it.
    assert stored.title == "Quel est le prix ?"
    assert [(m.role, m.content) for m in stored.messages] == [
        (MessageRole.USER, "Quel est le prix ?"),
        (MessageRole.ASSISTANT, "20 € [1]."),
        (MessageRole.USER, "et son engagement ?"),
        (MessageRole.ASSISTANT, "Un an [1]."),
    ]
    question, answer = stored.messages[:2]
    assert (question.search_query, question.sources) == ("Quel est le prix ? (autonome)", None)
    assert (answer.search_query, answer.sources) == (None, [source_to_json(SOURCE)])


@pytest.mark.integration
def test_history_is_the_latest_messages_oldest_first(session: Session) -> None:
    conversation = create_conversation(session)
    for number in range(1, 4):
        _save(session, conversation.id, f"question {number}", f"réponse {number}")

    assert load_history(session, conversation.id, limit=3) == [
        HistoryMessage(MessageRole.ASSISTANT, "réponse 2"),
        HistoryMessage(MessageRole.USER, "question 3"),
        HistoryMessage(MessageRole.ASSISTANT, "réponse 3"),
    ]
    assert load_history(session, conversation.id, limit=0) == []
    assert load_history(session, create_conversation(session).id, limit=6) == []


@pytest.mark.integration
def test_conversations_are_listed_most_recently_active_first(session: Session) -> None:
    older = create_conversation(session)
    newer = create_conversation(session)
    # now() is the transaction start time: make the dates differ explicitly.
    session.execute(
        text("UPDATE conversations SET updated_at = updated_at - interval '1 hour' WHERE id = :id"),
        {"id": newer.id},
    )
    _save(session, older.id, "q", "r")

    ids = [c.id for c in list_conversations(session)]

    assert ids.index(older.id) < ids.index(newer.id)


@pytest.mark.integration
def test_deleting_a_conversation_deletes_its_messages(session: Session) -> None:
    conversation = create_conversation(session)
    _save(session, conversation.id, "q", "r")

    assert delete_conversation(session, conversation.id)

    assert not conversation_exists(session, conversation.id)
    assert (
        session.scalars(select(Message).where(Message.conversation_id == conversation.id)).all()
        == []
    )
    assert not delete_conversation(session, conversation.id)


@pytest.mark.integration
def test_saving_into_a_deleted_conversation_does_nothing(session: Session) -> None:
    missing = uuid.uuid4()

    saved = save_exchange(session, missing, question="q", search_query="q", answer="r", sources=[])

    assert not saved
    assert session.get(Conversation, missing) is None


@pytest.mark.integration
def test_message_role_is_constrained(session: Session) -> None:
    conversation = create_conversation(session)

    with pytest.raises(IntegrityError):
        session.execute(
            text(
                "INSERT INTO messages (conversation_id, role, content) VALUES (:id, 'system', 'x')"
            ),
            {"id": conversation.id},
        )
