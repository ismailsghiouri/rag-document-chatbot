"""Upload validation is unit-tested without a database; the full flow is an integration test."""

import uuid
from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Chunk, Document
from app.db.session import get_engine, get_session
from tests.fakes import FakeEmbedder
from tests.pdf_utils import make_pdf


class _NoDatabase:
    """Session stand-in failing on any use: rejected uploads must not touch the database."""

    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"unexpected database access: session.{name}")


@pytest.fixture
def client(api: FastAPI) -> Iterator[TestClient]:
    with TestClient(api) as test_client:
        yield test_client


@pytest.fixture
def offline_client(api: FastAPI, client: TestClient) -> TestClient:
    api.dependency_overrides[get_session] = _NoDatabase
    api.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, max_upload_size_mb=1)
    return client


def _pdf_file(name: str, data: bytes) -> tuple[str, tuple[str, bytes, str]]:
    return ("files", (name, data, "application/pdf"))


def test_non_pdf_file_is_rejected(offline_client: TestClient) -> None:
    response = offline_client.post(
        "/documents", files=[("files", ("notes.txt", b"hello", "text/plain"))]
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "« notes.txt » n'est pas un fichier PDF."


def test_empty_file_is_rejected(offline_client: TestClient) -> None:
    response = offline_client.post("/documents", files=[_pdf_file("vide.pdf", b"")])

    assert response.status_code == 422
    assert "vide.pdf" in response.json()["detail"]


def test_invalid_pdf_is_rejected(offline_client: TestClient) -> None:
    response = offline_client.post("/documents", files=[_pdf_file("faux.pdf", b"not a pdf")])

    assert response.status_code == 422
    assert "n'est pas un PDF valide" in response.json()["detail"]


def test_pdf_without_text_is_rejected(offline_client: TestClient) -> None:
    response = offline_client.post("/documents", files=[_pdf_file("scan.pdf", make_pdf([[]]))])

    assert response.status_code == 422
    assert "aucun texte extractible" in response.json()["detail"]


def test_too_large_file_is_rejected(offline_client: TestClient) -> None:
    data = b"%PDF-1.7\n" + b"0" * (1024 * 1024)

    response = offline_client.post("/documents", files=[_pdf_file("gros.pdf", data)])

    assert response.status_code == 413
    assert "1 Mo" in response.json()["detail"]


def test_one_invalid_file_rejects_the_whole_upload(
    offline_client: TestClient, sample_pdf: bytes, fake_embedder: FakeEmbedder
) -> None:
    response = offline_client.post(
        "/documents",
        files=[_pdf_file("ok.pdf", sample_pdf), _pdf_file("faux.pdf", b"not a pdf")],
    )

    assert response.status_code == 422
    assert fake_embedder.calls == []


def test_upload_requires_at_least_one_file(offline_client: TestClient) -> None:
    assert offline_client.post("/documents").status_code == 422


def test_delete_rejects_malformed_id(offline_client: TestClient) -> None:
    assert offline_client.delete("/documents/not-a-uuid").status_code == 422


def test_get_rejects_malformed_id(offline_client: TestClient) -> None:
    assert offline_client.get("/documents/not-a-uuid").status_code == 422


@pytest.mark.integration
def test_upload_list_and_delete_documents(
    client: TestClient, sample_pdf: bytes, fake_embedder: FakeEmbedder
) -> None:
    created_ids: list[str] = []
    try:
        response = client.post(
            "/documents",
            files=[_pdf_file("rapport.pdf", sample_pdf), _pdf_file("copie.pdf", sample_pdf)],
        )
        assert response.status_code == 202
        created = response.json()
        created_ids = [d["id"] for d in created]
        assert [(d["filename"], d["pages"], d["status"], d["chunk_count"]) for d in created] == [
            ("rapport.pdf", 3, "processing", 0),
            ("copie.pdf", 3, "processing", 0),
        ]

        # TestClient runs the background tasks before returning the response.
        assert len(fake_embedder.calls) == 2
        indexed = client.get(f"/documents/{created_ids[0]}").json()
        assert indexed["status"] == "ready"
        assert indexed["error_message"] is None
        assert indexed["chunk_count"] >= 1

        with Session(get_engine()) as session:
            chunks = session.scalars(
                select(Chunk).where(Chunk.document_id == uuid.UUID(created_ids[0]))
            ).all()
        assert len(chunks) == indexed["chunk_count"]
        assert all(1 <= c.page_start <= c.page_end <= 3 for c in chunks)

        listed = {d["id"]: d for d in client.get("/documents").json()}
        assert set(created_ids) <= set(listed)
        assert listed[created_ids[1]]["status"] == "ready"

        assert client.delete(f"/documents/{created_ids[0]}").status_code == 204
        assert client.delete(f"/documents/{created_ids[0]}").status_code == 404
        assert client.get(f"/documents/{created_ids[0]}").status_code == 404
        listed_after = {d["id"] for d in client.get("/documents").json()}
        assert created_ids[0] not in listed_after
        assert created_ids[1] in listed_after
    finally:
        with Session(get_engine()) as session:
            for document_id in created_ids:
                document = session.get(Document, uuid.UUID(document_id))
                if document is not None:
                    session.delete(document)
            session.commit()
