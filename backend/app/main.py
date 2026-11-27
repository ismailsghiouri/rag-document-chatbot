import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from app.api import chat, conversations, documents, health, search
from app.core.config import Settings, get_settings
from app.db.session import get_sessionmaker
from app.embeddings.embedder import Embedder, load_embedder
from app.ingestion.service import fail_interrupted_documents
from app.llm.base import LLMConfigurationError, LLMProvider
from app.llm.factory import create_llm_provider
from app.retrieval.reranker import Reranker, load_reranker

logger = logging.getLogger(__name__)

EmbedderFactory = Callable[[Settings], Embedder]
RerankerFactory = Callable[[Settings], Reranker]
LLMFactory = Callable[[Settings], LLMProvider]


def create_app(
    *,
    embedder_factory: EmbedderFactory = load_embedder,
    reranker_factory: RerankerFactory = load_reranker,
    llm_factory: LLMFactory = create_llm_provider,
    recover_interrupted: bool = True,
) -> FastAPI:
    """Build the app. Tests pass fake model factories and skip the database recovery."""
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Loaded once, before serving any request: the first upload does not pay for it,
        # and a misconfigured model stops the server right away.
        app.state.embedder = embedder_factory(settings)
        app.state.reranker = reranker_factory(settings) if settings.reranker_enabled else None
        app.state.llm = _create_llm(llm_factory, settings)
        if recover_interrupted:
            _recover_interrupted_documents()
        yield

    app = FastAPI(title="RAG Document Chatbot API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(chat.router)
    app.include_router(conversations.router)
    return app


def _create_llm(llm_factory: LLMFactory, settings: Settings) -> LLMProvider | None:
    try:
        return llm_factory(settings)
    except LLMConfigurationError as exc:
        # Not fatal: documents can still be uploaded and searched; /chat answers 503.
        logger.warning(
            "Chat disabled, LLM provider %r not configured: %s", settings.llm_provider, exc
        )
        return None


def _recover_interrupted_documents() -> None:
    try:
        with get_sessionmaker()() as session:
            count = fail_interrupted_documents(session)
    except SQLAlchemyError:
        # Not fatal: /health reports the database as unavailable.
        logger.warning("Could not check for interrupted indexing", exc_info=True)
        return
    if count:
        logger.warning("%d document(s) left processing by a previous run marked as failed", count)


app = create_app()
