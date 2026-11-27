"""The /search route with a fake index: no database, no model."""

import uuid
from collections.abc import Iterator, Sequence
from typing import ClassVar

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.dependencies import get_reranker
from app.core.config import Settings, get_settings
from app.db.session import get_session
from app.retrieval.fulltext import FullTextMatches
from app.retrieval.service import DocumentFilter
from app.retrieval.types import Candidate
from tests.fakes import FakeReranker
from tests.retrieval.factories import DOCUMENT_ID, candidate

# Chunk 2 is returned by both retrievers.
CHUNK_2 = "préavis préavis"


class FakeIndex:
    # The document filter of every search, across instances (one per request).
    filters: ClassVar[list[DocumentFilter]] = []

    def __init__(self, session: object) -> None:
        pass

    def vector_search(
        self, query_embedding: Sequence[float], *, limit: int, document_ids: DocumentFilter
    ) -> list[Candidate]:
        FakeIndex.filters.append(document_ids)
        return [candidate(1, 0.9), candidate(2, 0.7, content=CHUNK_2)]

    def fulltext_search(
        self, expression: str, *, limit: int, document_ids: DocumentFilter
    ) -> FullTextMatches:
        FakeIndex.filters.append(document_ids)
        return FullTextMatches(query="'preavis'", candidates=[candidate(2, 0.2, content=CHUNK_2)])


@pytest.fixture
def client(api: FastAPI, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr("app.api.search.PostgresChunkIndex", FakeIndex)
    monkeypatch.setattr(FakeIndex, "filters", [])
    api.dependency_overrides[get_session] = lambda: None
    api.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, retrieval_top_k=5)
    api.dependency_overrides[get_reranker] = lambda: None
    with TestClient(api) as test_client:
        yield test_client


def test_search_returns_chunks_pages_and_scores(client: TestClient) -> None:
    response = client.get("/search", params={"q": "préavis"})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "préavis"
    assert body["fulltext_query"] == "'preavis'"
    assert (body["vector_candidates"], body["fulltext_candidates"]) == (2, 1)
    assert body["reranked"] is False
    first, second = body["results"]
    assert first == {
        "chunk_id": 2,
        "document_id": str(DOCUMENT_ID),
        "filename": "doc.pdf",
        "page_start": 2,
        "page_end": 3,
        "content": "préavis préavis",
        "scores": {
            "vector_rank": 2,
            "vector_similarity": 0.7,
            "fulltext_rank": 1,
            "fulltext_score": 0.2,
            "rrf": pytest.approx(1 / 62 + 1 / 61),
            "rerank": None,
        },
    }
    assert second["chunk_id"] == 1
    assert second["scores"]["fulltext_rank"] is None


def test_search_with_reranker_reports_rerank_scores(api: FastAPI, client: TestClient) -> None:
    api.dependency_overrides[get_reranker] = FakeReranker

    body = client.get("/search", params={"q": "préavis"}).json()

    assert body["reranked"] is True
    assert [hit["scores"]["rerank"] for hit in body["results"]] == [2.0, 0.0]


def test_search_covers_all_documents_by_default(client: TestClient) -> None:
    client.get("/search", params={"q": "préavis"})

    assert FakeIndex.filters == [None, None]


def test_search_can_be_restricted_to_some_documents(client: TestClient) -> None:
    first, second = uuid.uuid4(), uuid.uuid4()

    response = client.get(
        "/search", params={"q": "préavis", "document_id": [str(first), str(second)]}
    )

    assert response.status_code == 200
    assert FakeIndex.filters == [[first, second], [first, second]]


@pytest.mark.parametrize("params", [{}, {"q": ""}, {"q": "x" * 1001}])
def test_search_rejects_a_missing_or_invalid_query(
    client: TestClient, params: dict[str, str]
) -> None:
    assert client.get("/search", params=params).status_code == 422


def test_search_rejects_a_blank_query(client: TestClient) -> None:
    response = client.get("/search", params={"q": "   "})

    assert response.status_code == 422
    assert response.json()["detail"] == "La question est vide."
