"""The /conversations routes with a fake service: no database."""

import uuid
from collections.abc import Iterator
from datetime import UTC, datetime

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.api.chat import CONVERSATION_NOT_FOUND_MESSAGE
from app.db.models import Conversation, Message, MessageRole
from app.db.session import get_session
from tests.retrieval.factories import DOCUMENT_ID

CONVERSATION_ID = uuid.UUID("00000000-0000-0000-0000-0000000000c1")
CREATED = datetime(2026, 10, 11, 9, 0, tzinfo=UTC)
UPDATED = datetime(2026, 10, 11, 9, 5, tzinfo=UTC)
SOURCE = {
    "number": 1,
    "chunk_id": 7,
    "document_id": str(DOCUMENT_ID),
    "filename": "tarifs.pdf",
    "page_start": 3,
    "page_end": 3,
    "excerpt": "L'abonnement Pro coûte 20 € par mois.",
    "cited": True,
}


def _conversation() -> Conversation:
    conversation = Conversation(
        id=CONVERSATION_ID, title="Quel est le prix ?", created_at=CREATED, updated_at=UPDATED
    )
    conversation.messages = [
        Message(
            id=1,
            role=MessageRole.USER,
            content="et son prix ?",
            search_query="Quel est le prix de l'abonnement Pro ?",
            sources=None,
            created_at=UPDATED,
        ),
        Message(
            id=2,
            role=MessageRole.ASSISTANT,
            content="20 € par mois [1].",
            search_query=None,
            sources=[SOURCE],
            created_at=UPDATED,
        ),
    ]
    return conversation


@pytest.fixture
def client(api: FastAPI, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    def get(session: Session, conversation_id: uuid.UUID) -> Conversation | None:
        return _conversation() if conversation_id == CONVERSATION_ID else None

    monkeypatch.setattr("app.api.conversations.get_conversation", get)
    monkeypatch.setattr("app.api.conversations.list_conversations", lambda _: [_conversation()])
    monkeypatch.setattr(
        "app.api.conversations.create_conversation",
        lambda _: Conversation(
            id=CONVERSATION_ID, title=None, created_at=CREATED, updated_at=CREATED
        ),
    )
    monkeypatch.setattr(
        "app.api.conversations.delete_conversation",
        lambda session, conversation_id: conversation_id == CONVERSATION_ID,
    )
    api.dependency_overrides[get_session] = lambda: None
    with TestClient(api) as test_client:
        yield test_client


def test_create_conversation(client: TestClient) -> None:
    response = client.post("/conversations")

    assert response.status_code == 201
    assert response.json() == {
        "id": str(CONVERSATION_ID),
        "title": None,
        "created_at": "2026-10-11T09:00:00Z",
        "updated_at": "2026-10-11T09:00:00Z",
    }


def test_list_conversations(client: TestClient) -> None:
    response = client.get("/conversations")

    assert response.status_code == 200
    assert [c["title"] for c in response.json()] == ["Quel est le prix ?"]
    assert "messages" not in response.json()[0]


def test_get_conversation_with_its_messages_and_sources(client: TestClient) -> None:
    response = client.get(f"/conversations/{CONVERSATION_ID}")

    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "Quel est le prix ?"
    question, answer = body["messages"]
    assert question == {
        "id": 1,
        "role": "user",
        "content": "et son prix ?",
        "search_query": "Quel est le prix de l'abonnement Pro ?",
        "sources": None,
        "created_at": "2026-10-11T09:05:00Z",
    }
    assert answer["role"] == "assistant"
    assert answer["sources"] == [SOURCE]


def test_unknown_conversation_is_404(client: TestClient) -> None:
    response = client.get(f"/conversations/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json()["detail"] == CONVERSATION_NOT_FOUND_MESSAGE


def test_delete_conversation(client: TestClient) -> None:
    assert client.delete(f"/conversations/{CONVERSATION_ID}").status_code == 204
    assert client.delete(f"/conversations/{uuid.uuid4()}").status_code == 404
