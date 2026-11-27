import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_read_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "ollama"
    assert settings.chunk_size == 500
    assert settings.chunk_overlap == 50


def test_settings_reject_unknown_llm_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_reject_overlap_not_smaller_than_chunk_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHUNK_SIZE", "100")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")

    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(_env_file=None)


def test_settings_reject_fewer_rerank_candidates_than_final_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RETRIEVAL_TOP_K", "5")
    monkeypatch.setenv("RERANK_CANDIDATES", "4")

    with pytest.raises(ValidationError, match="RERANK_CANDIDATES"):
        Settings(_env_file=None)


def test_retrieval_defaults() -> None:
    settings = Settings(_env_file=None)

    assert (settings.vector_top_k, settings.fulltext_top_k, settings.retrieval_top_k) == (20, 20, 5)
    assert settings.rrf_k == 60
    assert settings.reranker_enabled is False
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert settings.rerank_candidates == 20


def test_gemini_api_key_is_not_leaked_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret")

    settings = Settings(_env_file=None)

    assert "super-secret" not in repr(settings)
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == "super-secret"


@pytest.mark.parametrize(
    "url",
    [
        "postgres://user:pw@db.example.com:5432/rag",
        "postgresql://user:pw@db.example.com:5432/rag",
        "postgresql+psycopg://user:pw@db.example.com:5432/rag",
    ],
)
def test_database_url_uses_psycopg_driver(monkeypatch: pytest.MonkeyPatch, url: str) -> None:
    monkeypatch.setenv("DATABASE_URL", url)

    settings = Settings(_env_file=None)

    assert settings.database_url == "postgresql+psycopg://user:pw@db.example.com:5432/rag"
