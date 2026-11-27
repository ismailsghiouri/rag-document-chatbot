from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.health import get_database_ping


@pytest.fixture
def client(api: FastAPI) -> Iterator[TestClient]:
    with TestClient(api) as test_client:
        yield test_client


def test_health_ok_when_database_reachable(api: FastAPI, client: TestClient) -> None:
    api.dependency_overrides[get_database_ping] = lambda: lambda: True

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_degraded_when_database_unreachable(api: FastAPI, client: TestClient) -> None:
    api.dependency_overrides[get_database_ping] = lambda: lambda: False

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "database": "unavailable"}
