"""The /chat route with a fake index, document counts, conversations and LLM: no database,
no model, no network."""

import json
import uuid
from collections.abc import Iterator, Sequence
from typing import Any, ClassVar

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.api.chat import (
    CONVERSATION_NOT_FOUND_MESSAGE,
    DOCUMENTS_NOT_FOUND_MESSAGE,
    EMPTY_QUESTION_MESSAGE,
    GENERATION_FAILED_MESSAGE,
    GENERATION_INTERRUPTED_MESSAGE,
    INDEXING_MESSAGE,
    LLM_NOT_CONFIGURED_MESSAGE,
    NO_DOCUMENTS_MESSAGE,
    SAVE_FAILED_MESSAGE,
    SELECTION_NOT_READY_MESSAGE,
)
from app.api.dependencies import get_reranker
from app.core.config import Settings, get_settings
from app.db.models import DocumentStatus, MessageRole
from app.db.session import get_session, get_sessionmaker
from app.llm.base import LLMConfigurationError
from app.main import create_app
from app.rag.citations import Source
from app.rag.rewrite import REWRITE_SYSTEM_PROMPT, HistoryMessage
from app.retrieval.fulltext import FullTextMatches
from app.retrieval.service import DocumentFilter
from app.retrieval.types import Candidate
from tests.fakes import FakeEmbedder, FakeLLM, FakeReranker
from tests.retrieval.factories import DOCUMENT_ID, candidate

QUESTION = "Quel est le préavis ?"
CONVERSATION_ID = uuid.UUID("00000000-0000-0000-0000-0000000000c1")
HISTORY = [
    HistoryMessage(MessageRole.USER, "Que dit le contrat de travail ?"),
    HistoryMessage(MessageRole.ASSISTANT, "Il fixe la durée du travail [1]."),
]


class FakeIndex:
    # The document filter of every search, across instances (one per request).
    filters: ClassVar[list[DocumentFilter]] = []

    def __init__(self, session: object) -> None:
        pass

    def vector_search(
        self, query_embedding: Sequence[float], *, limit: int, document_ids: DocumentFilter
    ) -> list[Candidate]:
        return [candidate(1, 0.9, content="Le préavis est de trois mois."), candidate(2, 0.5)]

    def fulltext_search(
        self, expression: str, *, limit: int, document_ids: DocumentFilter
    ) -> FullTextMatches:
        FakeIndex.filters.append(document_ids)
        return FullTextMatches(query="'preavis'", candidates=[])


class FakeSession:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "FakeSession":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class FakeConversations:
    """Stands for the conversation service; one conversation, CONVERSATION_ID."""

    def __init__(self) -> None:
        self.history = list(HISTORY)
        self.history_limits: list[int] = []
        self.saved: list[dict[str, Any]] = []
        self.save_error: Exception | None = None

    def exists(self, session: Session, conversation_id: uuid.UUID) -> bool:
        return conversation_id == CONVERSATION_ID

    def load_history(
        self, session: Session, conversation_id: uuid.UUID, *, limit: int
    ) -> list[HistoryMessage]:
        self.history_limits.append(limit)
        return self.history

    def save_exchange(
        self,
        session: Session,
        conversation_id: uuid.UUID,
        *,
        question: str,
        search_query: str,
        answer: str,
        sources: Sequence[Source],
    ) -> bool:
        if self.save_error is not None:
            raise self.save_error
        self.saved.append(
            {
                "conversation_id": conversation_id,
                "question": question,
                "search_query": search_query,
                "answer": answer,
                "sources": [(s.number, s.chunk_id, s.cited) for s in sources],
            }
        )
        return True


@pytest.fixture
def counts(monkeypatch: pytest.MonkeyPatch) -> dict[DocumentStatus, int]:
    """The document counts seen by the route; one ready document unless a test changes it."""
    counts = {DocumentStatus.READY: 1}

    def fake_count(
        session: Session, document_ids: Sequence[uuid.UUID] | None = None
    ) -> dict[DocumentStatus, int]:
        return counts

    monkeypatch.setattr("app.api.chat.count_documents_by_status", fake_count)
    return counts


@pytest.fixture
def conversations(monkeypatch: pytest.MonkeyPatch) -> FakeConversations:
    fake = FakeConversations()
    monkeypatch.setattr("app.api.chat.conversation_exists", fake.exists)
    monkeypatch.setattr("app.api.chat.load_history", fake.load_history)
    monkeypatch.setattr("app.api.chat.save_exchange", fake.save_exchange)
    return fake


@pytest.fixture
def session() -> FakeSession:
    return FakeSession()


@pytest.fixture
def client(
    api: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    counts: dict[DocumentStatus, int],
    conversations: FakeConversations,
    session: FakeSession,
) -> Iterator[TestClient]:
    monkeypatch.setattr("app.api.chat.PostgresChunkIndex", FakeIndex)
    monkeypatch.setattr(FakeIndex, "filters", [])
    api.dependency_overrides[get_session] = lambda: session
    api.dependency_overrides[get_sessionmaker] = lambda: FakeSession
    api.dependency_overrides[get_settings] = lambda: Settings(
        _env_file=None, retrieval_top_k=5, conversation_history_messages=4
    )
    api.dependency_overrides[get_reranker] = lambda: None
    with TestClient(api) as test_client:
        yield test_client


def _events(body: str) -> list[tuple[str, object]]:
    """Parse a server-sent event stream into (event, decoded JSON data) pairs."""
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_chat_streams_the_answer_then_the_sources(
    client: TestClient,
    fake_llm: FakeLLM,
    fake_embedder: FakeEmbedder,
    session: FakeSession,
    conversations: FakeConversations,
) -> None:
    fake_llm.fragments = ["Le préavis est de trois mois", " [1]."]

    response = client.post("/chat", json={"question": f"  {QUESTION} "})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _events(response.text)
    assert events[:3] == [
        ("search", {"query": QUESTION}),
        ("token", {"text": "Le préavis est de trois mois"}),
        ("token", {"text": " [1]."}),
    ]
    assert events[3] == (
        "sources",
        {
            "sources": [
                {
                    "number": 1,
                    "chunk_id": 1,
                    "document_id": str(DOCUMENT_ID),
                    "filename": "doc.pdf",
                    "page_start": 1,
                    "page_end": 2,
                    "excerpt": "Le préavis est de trois mois.",
                    "cited": True,
                },
                {
                    "number": 2,
                    "chunk_id": 2,
                    "document_id": str(DOCUMENT_ID),
                    "filename": "doc.pdf",
                    "page_start": 2,
                    "page_end": 3,
                    "excerpt": "chunk 2",
                    "cited": False,
                },
            ]
        },
    )
    assert events[4] == ("done", {})
    assert len(events) == 5
    # The question reaches the LLM stripped, with the numbered context.
    ((prompt, system),) = fake_llm.calls
    assert prompt.startswith("Contexte :\n\n[1] doc.pdf, p. 1-2 — Le préavis est de trois mois.")
    assert prompt.endswith(f"Question : {QUESTION}")
    assert system is not None
    # Without a conversation: no rewriting, all the documents, nothing saved.
    assert fake_llm.generate_calls == []
    assert fake_embedder.queries == [QUESTION]
    assert FakeIndex.filters == [None]
    assert conversations.saved == []
    # The database connection is released before the answer is streamed.
    assert session.closed


def test_a_follow_up_question_is_rewritten_searched_answered_and_saved(
    client: TestClient,
    fake_llm: FakeLLM,
    fake_embedder: FakeEmbedder,
    conversations: FakeConversations,
) -> None:
    fake_llm.generated = "Quel est le préavis du contrat de travail ?"
    fake_llm.fragments = ["Trois mois", " [1]."]

    response = client.post(
        "/chat", json={"question": "Et le préavis ?", "conversation_id": str(CONVERSATION_ID)}
    )

    assert response.status_code == 200
    events = _events(response.text)
    assert events[0] == ("search", {"query": "Quel est le préavis du contrat de travail ?"})
    assert events[-1] == ("done", {})
    # The history (limited by CONVERSATION_HISTORY_MESSAGES) is given to the rewriting...
    assert conversations.history_limits == [4]
    ((rewrite_prompt, rewrite_system),) = fake_llm.generate_calls
    assert rewrite_system == REWRITE_SYSTEM_PROMPT
    assert "Utilisateur : Que dit le contrat de travail ?" in rewrite_prompt
    assert "Dernière question : Et le préavis ?" in rewrite_prompt
    # ... and the standalone question is both searched and answered.
    assert fake_embedder.queries == ["Quel est le préavis du contrat de travail ?"]
    ((prompt, _),) = fake_llm.calls
    assert prompt.endswith("Question : Quel est le préavis du contrat de travail ?")
    # The exchange keeps the question as asked, and the question searched.
    assert conversations.saved == [
        {
            "conversation_id": CONVERSATION_ID,
            "question": "Et le préavis ?",
            "search_query": "Quel est le préavis du contrat de travail ?",
            "answer": "Trois mois [1].",
            "sources": [(1, 1, True), (2, 2, False)],
        }
    ]


def test_the_first_question_of_a_conversation_is_not_rewritten(
    client: TestClient, fake_llm: FakeLLM, conversations: FakeConversations
) -> None:
    conversations.history = []

    response = client.post(
        "/chat", json={"question": QUESTION, "conversation_id": str(CONVERSATION_ID)}
    )

    assert _events(response.text)[0] == ("search", {"query": QUESTION})
    assert fake_llm.generate_calls == []
    assert [saved["search_query"] for saved in conversations.saved] == [QUESTION]


def test_chat_refuses_an_unknown_conversation(client: TestClient, fake_llm: FakeLLM) -> None:
    response = client.post(
        "/chat", json={"question": QUESTION, "conversation_id": str(uuid.uuid4())}
    )

    assert response.status_code == 404
    assert response.json()["detail"] == CONVERSATION_NOT_FOUND_MESSAGE
    assert fake_llm.calls == fake_llm.generate_calls == []


def test_chat_returns_502_when_the_rewriting_fails(
    client: TestClient, fake_llm: FakeLLM, conversations: FakeConversations
) -> None:
    fake_llm.generate_fails = True

    response = client.post(
        "/chat", json={"question": QUESTION, "conversation_id": str(CONVERSATION_ID)}
    )

    assert response.status_code == 502
    assert response.json()["detail"] == GENERATION_FAILED_MESSAGE
    assert fake_llm.calls == []
    assert conversations.saved == []


def test_an_interrupted_answer_is_not_saved(
    client: TestClient, fake_llm: FakeLLM, conversations: FakeConversations
) -> None:
    fake_llm.fragments = ["Le préavis", " est"]
    fake_llm.fail_at = 1

    response = client.post(
        "/chat", json={"question": QUESTION, "conversation_id": str(CONVERSATION_ID)}
    )

    assert _events(response.text)[-1] == ("error", {"message": GENERATION_INTERRUPTED_MESSAGE})
    assert conversations.saved == []


def test_chat_reports_an_answer_that_could_not_be_saved(
    client: TestClient, conversations: FakeConversations
) -> None:
    conversations.save_error = OperationalError("INSERT", {}, Exception("connection lost"))

    response = client.post(
        "/chat", json={"question": QUESTION, "conversation_id": str(CONVERSATION_ID)}
    )

    names = [name for name, _ in _events(response.text)]
    assert names == ["search", "token", "token", "sources", "error"]
    assert _events(response.text)[-1] == ("error", {"message": SAVE_FAILED_MESSAGE})


def test_chat_searches_only_the_selected_documents(
    client: TestClient, counts: dict[DocumentStatus, int]
) -> None:
    counts[DocumentStatus.READY] = 2
    first, second = uuid.uuid4(), uuid.uuid4()

    response = client.post(
        "/chat",
        json={"question": QUESTION, "document_ids": [str(first), str(second), str(first)]},
    )

    assert response.status_code == 200
    # Duplicates are dropped.
    assert FakeIndex.filters == [[first, second]]


@pytest.mark.parametrize(
    ("document_counts", "status_code", "message"),
    [
        # One of the two selected documents does not exist.
        ({DocumentStatus.READY: 1}, 404, DOCUMENTS_NOT_FOUND_MESSAGE),
        ({DocumentStatus.READY: 0, DocumentStatus.ERROR: 2}, 409, SELECTION_NOT_READY_MESSAGE),
        ({DocumentStatus.PROCESSING: 1, DocumentStatus.ERROR: 1}, 409, INDEXING_MESSAGE),
    ],
)
def test_chat_refuses_a_selection_that_cannot_be_searched(
    client: TestClient,
    fake_llm: FakeLLM,
    counts: dict[DocumentStatus, int],
    document_counts: dict[DocumentStatus, int],
    status_code: int,
    message: str,
) -> None:
    counts.clear()
    counts.update(document_counts)

    response = client.post(
        "/chat",
        json={"question": QUESTION, "document_ids": [str(uuid.uuid4()), str(uuid.uuid4())]},
    )

    assert response.status_code == status_code
    assert response.json()["detail"] == message
    assert fake_llm.calls == []


@pytest.mark.parametrize(
    ("document_counts", "message"),
    [
        ({}, NO_DOCUMENTS_MESSAGE),
        ({DocumentStatus.ERROR: 1}, NO_DOCUMENTS_MESSAGE),
        ({DocumentStatus.PROCESSING: 1}, INDEXING_MESSAGE),
    ],
)
def test_chat_refuses_when_no_document_is_ready(
    client: TestClient,
    fake_llm: FakeLLM,
    counts: dict[DocumentStatus, int],
    document_counts: dict[DocumentStatus, int],
    message: str,
) -> None:
    counts.clear()
    counts.update(document_counts)

    response = client.post("/chat", json={"question": QUESTION})

    assert response.status_code == 409
    assert response.json()["detail"] == message
    assert fake_llm.calls == []


def test_chat_returns_502_when_the_llm_fails_before_answering(
    client: TestClient, fake_llm: FakeLLM
) -> None:
    fake_llm.fail_at = 0

    response = client.post("/chat", json={"question": QUESTION})

    assert response.status_code == 502
    assert response.json()["detail"] == GENERATION_FAILED_MESSAGE


def test_chat_sends_an_error_event_when_the_llm_fails_midway(
    client: TestClient, fake_llm: FakeLLM
) -> None:
    fake_llm.fragments = ["Le préavis", " est"]
    fake_llm.fail_at = 1

    response = client.post("/chat", json={"question": QUESTION})

    assert response.status_code == 200
    assert _events(response.text) == [
        ("search", {"query": QUESTION}),
        ("token", {"text": "Le préavis"}),
        ("error", {"message": GENERATION_INTERRUPTED_MESSAGE}),
    ]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "x" * 1001},
        {"question": QUESTION, "document_ids": []},
        {"question": QUESTION, "document_ids": ["pas-un-uuid"]},
        {"question": QUESTION, "conversation_id": "pas-un-uuid"},
    ],
)
def test_chat_rejects_a_missing_or_invalid_field(client: TestClient, body: dict[str, Any]) -> None:
    assert client.post("/chat", json=body).status_code == 422


def test_chat_rejects_a_blank_question(client: TestClient) -> None:
    response = client.post("/chat", json={"question": "   "})

    assert response.status_code == 422
    assert response.json()["detail"] == EMPTY_QUESTION_MESSAGE


def test_chat_returns_503_when_the_llm_is_not_configured(
    monkeypatch: pytest.MonkeyPatch, counts: dict[DocumentStatus, int]
) -> None:
    def unconfigured(settings: Settings) -> FakeLLM:
        raise LLMConfigurationError("GEMINI_API_KEY is not set")

    app = create_app(
        embedder_factory=lambda _: FakeEmbedder(),
        reranker_factory=lambda _: FakeReranker(),
        llm_factory=unconfigured,
        recover_interrupted=False,
    )
    app.dependency_overrides[get_session] = FakeSession
    app.dependency_overrides[get_sessionmaker] = lambda: FakeSession

    # The app still starts: only the chat is unavailable.
    with TestClient(app) as client:
        response = client.post("/chat", json={"question": QUESTION})

    assert response.status_code == 503
    assert response.json()["detail"] == LLM_NOT_CONFIGURED_MESSAGE
