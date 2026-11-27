"""Dependencies shared by the routes."""

from fastapi import Request

from app.embeddings.embedder import Embedder
from app.llm.base import LLMProvider
from app.retrieval.reranker import Reranker


def get_embedder(request: Request) -> Embedder:
    """The model loaded once at startup (see `app.main.lifespan`)."""
    embedder: Embedder = request.app.state.embedder
    return embedder


def get_reranker(request: Request) -> Reranker | None:
    """The cross-encoder loaded at startup, or None when RERANKER_ENABLED is false."""
    reranker: Reranker | None = request.app.state.reranker
    return reranker


def get_llm(request: Request) -> LLMProvider | None:
    """The provider chosen by LLM_PROVIDER, or None when it is not configured."""
    llm: LLMProvider | None = request.app.state.llm
    return llm
