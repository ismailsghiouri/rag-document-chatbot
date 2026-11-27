"""Application settings, loaded from environment variables and optional `.env` files."""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_REPO_ROOT = _BACKEND_DIR.parent

LLMProviderName = Literal["gemini", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # Later files take precedence; missing files are ignored.
        env_file=(_REPO_ROOT / ".env", _BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Port 5433: the host port docker-compose publishes postgres on.
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5433/rag"

    # E5 models expect every input to start with "query: " or "passage: ". Set both
    # prefixes to "" for a model trained without them.
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_query_prefix: str = "query: "
    embedding_passage_prefix: str = "passage: "
    embedding_batch_size: int = Field(default=32, gt=0)
    # Chunk size and overlap are expressed in tokens.
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)
    # Hybrid search: each retriever returns its own top k, fused by Reciprocal Rank Fusion;
    # `retrieval_top_k` chunks are kept in the end.
    vector_top_k: int = Field(default=20, gt=0)
    fulltext_top_k: int = Field(default=20, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    retrieval_top_k: int = Field(default=5, gt=0)
    # Optional cross-encoder reranking of the `rerank_candidates` best fused chunks.
    reranker_enabled: bool = False
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_candidates: int = Field(default=20, gt=0)
    # Latest messages of a conversation used to rewrite a follow-up question into a
    # standalone one before searching; 0 disables the rewriting.
    conversation_history_messages: int = Field(default=6, ge=0)

    llm_provider: LLMProviderName = "gemini"
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    # Low temperature: answers must stick to the retrieved context.
    llm_temperature: float = Field(default=0.2, ge=0, le=2)
    # Maximum wait for the LLM to connect, or between two fragments of the answer.
    llm_timeout_seconds: float = Field(default=120, gt=0)

    max_upload_size_mb: int = Field(default=20, gt=0)

    cors_origins: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

    @field_validator("database_url")
    @classmethod
    def _use_psycopg_driver(cls, url: str) -> str:
        # Hosting providers (Render, Railway, Heroku...) hand out `postgres://` or
        # `postgresql://` URLs, which SQLAlchemy maps to psycopg2; only psycopg 3 is installed.
        for scheme in ("postgres://", "postgresql://"):
            if url.startswith(scheme):
                return "postgresql+psycopg://" + url.removeprefix(scheme)
        return url

    @model_validator(mode="after")
    def _check_chunking(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be strictly smaller than CHUNK_SIZE")
        return self

    @model_validator(mode="after")
    def _check_reranking(self) -> Self:
        if self.rerank_candidates < self.retrieval_top_k:
            raise ValueError("RERANK_CANDIDATES must be at least RETRIEVAL_TOP_K")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
