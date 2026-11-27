"""Question answering over the indexed documents, streamed as server-sent events."""

import logging
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import chain
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.api.dependencies import get_embedder, get_llm, get_reranker
from app.conversations.service import conversation_exists, load_history, save_exchange
from app.core.config import Settings, get_settings
from app.db.session import get_session, get_sessionmaker
from app.embeddings.embedder import Embedder
from app.ingestion.service import count_documents_by_status
from app.llm.base import LLMError, LLMProvider
from app.rag.citations import Source
from app.rag.rewrite import HistoryMessage, rewrite_question
from app.rag.service import (
    AnswerDelta,
    AnswerEvent,
    AnswerSources,
    NoDocumentsError,
    answer_question,
    ensure_documents_ready,
)
from app.retrieval.reranker import Reranker
from app.retrieval.service import PostgresChunkIndex, SearchParams, hybrid_search

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

MAX_QUESTION_LENGTH = 1000
MAX_DOCUMENT_FILTER = 100

# Shown to the user (hence in French).
EMPTY_QUESTION_MESSAGE = "La question est vide."
NO_DOCUMENTS_MESSAGE = "Aucun document n'est chargé. Importez un PDF avant de poser une question."
INDEXING_MESSAGE = "Vos documents sont en cours d'indexation. Réessayez dans quelques instants."
SELECTION_NOT_READY_MESSAGE = (
    "Aucun des documents sélectionnés ne peut être interrogé. Sélectionnez un document indexé."
)
DOCUMENTS_NOT_FOUND_MESSAGE = "Un ou plusieurs documents sélectionnés sont introuvables."
CONVERSATION_NOT_FOUND_MESSAGE = "Conversation introuvable."
LLM_NOT_CONFIGURED_MESSAGE = (
    "Le service de génération n'est pas configuré. Vérifiez la configuration du serveur."
)
GENERATION_FAILED_MESSAGE = (
    "Le service de génération est indisponible pour le moment. Réessayez plus tard."
)
GENERATION_INTERRUPTED_MESSAGE = "La génération de la réponse a été interrompue. Réessayez."
SAVE_FAILED_MESSAGE = "La réponse n'a pas pu être enregistrée dans la conversation."

# Called with the complete answer and its sources, before the `done` event.
OnComplete = Callable[[str, Sequence[Source]], None]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)
    # Follow-up questions are rewritten from its history, and the exchange is saved in it.
    # Null: a one-off question, neither rewritten nor saved.
    conversation_id: uuid.UUID | None = None
    # Search only these documents. Null: all the documents.
    document_ids: list[uuid.UUID] | None = Field(
        default=None, min_length=1, max_length=MAX_DOCUMENT_FILTER
    )


class SourceResponse(BaseModel):
    # The number cited in the answer, e.g. 2 for "[2]".
    number: int
    chunk_id: int
    document_id: uuid.UUID
    filename: str
    page_start: int
    page_end: int
    excerpt: str
    cited: bool

    @classmethod
    def from_source(cls, source: Source) -> "SourceResponse":
        return cls(
            number=source.number,
            chunk_id=source.chunk_id,
            document_id=source.document_id,
            filename=source.filename,
            page_start=source.page_start,
            page_end=source.page_end,
            excerpt=source.excerpt,
            cited=source.cited,
        )


class SearchEvent(BaseModel):
    # The standalone question actually searched and answered.
    query: str


class TokenEvent(BaseModel):
    text: str


class SourcesEvent(BaseModel):
    sources: list[SourceResponse]


class ErrorEvent(BaseModel):
    message: str


class DoneEvent(BaseModel):
    pass


@router.post(
    "",
    response_class=StreamingResponse,
    responses={
        200: {"content": {"text/event-stream": {}}, "description": "Server-sent events"},
        404: {"description": "Unknown conversation or document"},
        409: {"description": "No document ready to be searched"},
        502: {"description": "The LLM failed before answering"},
        503: {"description": "No LLM provider configured"},
    },
)
def chat(
    request: ChatRequest,
    session: Annotated[Session, Depends(get_session)],
    session_factory: Annotated[sessionmaker[Session], Depends(get_sessionmaker)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    reranker: Annotated[Reranker | None, Depends(get_reranker)],
    llm: Annotated[LLMProvider | None, Depends(get_llm)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> StreamingResponse:
    """Answer a question from the documents, as a stream of server-sent events:

    - `search` (`{"query": ...}`): the question searched, made standalone from the history;
    - `token` (`{"text": ...}`), repeated: the next fragment of the answer;
    - `sources` (`{"sources": [...]}`): the context chunks, numbered as cited in the answer;
    - `done` (`{}`): the end of the stream, once the exchange is saved in the conversation;
    - `error` (`{"message": ...}`): the generation failed midway (in place of `sources`), or
      the exchange could not be saved (in place of `done`).

    Every refusal (unknown conversation or document, no document ready, no LLM, LLM
    unreachable) is an HTTP error sent before the stream starts, with a `detail` meant to
    be displayed as is.
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, detail=EMPTY_QUESTION_MESSAGE)
    if llm is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=LLM_NOT_CONFIGURED_MESSAGE)

    conversation_id = request.conversation_id
    history: list[HistoryMessage] = []
    if conversation_id is not None:
        if not conversation_exists(session, conversation_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, detail=CONVERSATION_NOT_FOUND_MESSAGE)
        history = load_history(
            session, conversation_id, limit=settings.conversation_history_messages
        )
    document_ids = _check_documents(session, request.document_ids)
    # Rewriting the question and streaming the answer take seconds: give the connection back
    # to the pool meanwhile (the session takes a new one when the search needs it).
    session.close()

    try:
        search_query = rewrite_question(question, history, llm=llm)
    except LLMError as exc:
        logger.exception("LLM failed while rewriting the question")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=GENERATION_FAILED_MESSAGE) from exc

    result = hybrid_search(
        search_query,
        index=PostgresChunkIndex(session),
        embedder=embedder,
        reranker=reranker,
        params=SearchParams.from_settings(settings),
        document_ids=document_ids,
    )
    session.close()

    events = answer_question(search_query, result.chunks, llm=llm)
    try:
        # Waiting for the first fragment turns an unreachable or misconfigured LLM into an
        # HTTP error rather than a stream that fails right away.
        first = next(events)
    except LLMError as exc:
        logger.exception("LLM failed before answering")
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, detail=GENERATION_FAILED_MESSAGE) from exc

    on_complete: OnComplete | None = None
    if conversation_id is not None:
        on_complete = _saver(session_factory, conversation_id, question, search_query)

    return StreamingResponse(
        _sse_stream(search_query, chain([first], events), on_complete),
        media_type="text/event-stream",
        # Disable caching and proxy buffering, which would hold the fragments back.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _check_documents(
    session: Session, document_ids: list[uuid.UUID] | None
) -> list[uuid.UUID] | None:
    """The documents to search (deduplicated), once checked that one of them is ready."""
    if document_ids is not None:
        document_ids = list(dict.fromkeys(document_ids))
    counts = count_documents_by_status(session, document_ids)
    if document_ids is not None and sum(counts.values()) < len(document_ids):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=DOCUMENTS_NOT_FOUND_MESSAGE)
    try:
        ensure_documents_ready(counts)
    except NoDocumentsError as exc:
        if exc.indexing:
            message = INDEXING_MESSAGE
        elif document_ids is not None:
            message = SELECTION_NOT_READY_MESSAGE
        else:
            message = NO_DOCUMENTS_MESSAGE
        raise HTTPException(status.HTTP_409_CONFLICT, detail=message) from exc
    return document_ids


def _saver(
    session_factory: sessionmaker[Session],
    conversation_id: uuid.UUID,
    question: str,
    search_query: str,
) -> OnComplete:
    """Save the exchange in the conversation, in a new session: the request's is closed."""

    def save(answer: str, sources: Sequence[Source]) -> None:
        with session_factory() as session:
            saved = save_exchange(
                session,
                conversation_id,
                question=question,
                search_query=search_query,
                answer=answer,
                sources=sources,
            )
        if not saved:
            logger.info("Conversation %s was deleted while answering", conversation_id)

    return save


def _sse_stream(
    search_query: str, events: Iterable[AnswerEvent], on_complete: OnComplete | None
) -> Iterator[str]:
    yield _sse("search", SearchEvent(query=search_query))
    parts: list[str] = []
    try:
        for event in events:
            match event:
                case AnswerDelta(text=text):
                    parts.append(text)
                    yield _sse("token", TokenEvent(text=text))
                case AnswerSources(sources=sources):
                    payload = [SourceResponse.from_source(source) for source in sources]
                    yield _sse("sources", SourcesEvent(sources=payload))
                    if on_complete is not None:
                        on_complete("".join(parts), sources)
    except LLMError:
        logger.exception("LLM failed while answering")
        yield _sse("error", ErrorEvent(message=GENERATION_INTERRUPTED_MESSAGE))
        return
    except SQLAlchemyError:
        logger.exception("Could not save the exchange")
        yield _sse("error", ErrorEvent(message=SAVE_FAILED_MESSAGE))
        return
    yield _sse("done", DoneEvent())


def _sse(event: str, data: BaseModel) -> str:
    # JSON never contains a raw newline, so each payload fits on a single `data:` line.
    return f"event: {event}\ndata: {data.model_dump_json()}\n\n"
