"""Answer generation: retrieved chunks -> prompt -> streamed LLM answer -> sources.

    chunks ─ build_prompt ─ LLMProvider.stream ─┬─ AnswerDelta, AnswerDelta, ...
                                                └─ AnswerSources (once the answer is complete)

Retrieval happens before (see `app.retrieval.service.hybrid_search`), so that a refusal can be
returned before the stream starts; this module never touches the database.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from app.db.models import DocumentStatus
from app.llm.base import LLMProvider
from app.rag.citations import Source, build_sources
from app.rag.prompt import NOT_FOUND_ANSWER, SYSTEM_PROMPT, build_prompt
from app.retrieval.types import RetrievedChunk


class NoDocumentsError(Exception):
    """No document can be searched yet."""

    def __init__(self, *, indexing: bool) -> None:
        super().__init__("documents still indexing" if indexing else "no document uploaded")
        # True when documents exist but none has finished indexing.
        self.indexing = indexing


@dataclass(frozen=True, slots=True)
class AnswerDelta:
    """The next fragment of the answer."""

    text: str


@dataclass(frozen=True, slots=True)
class AnswerSources:
    """The sources of the complete answer: always the last event."""

    sources: list[Source]


AnswerEvent = AnswerDelta | AnswerSources


def ensure_documents_ready(counts: Mapping[DocumentStatus, int]) -> None:
    """Raise `NoDocumentsError` unless at least one document is ready to be searched."""
    if counts.get(DocumentStatus.READY, 0) == 0:
        raise NoDocumentsError(indexing=counts.get(DocumentStatus.PROCESSING, 0) > 0)


def answer_question(
    question: str, chunks: Sequence[RetrievedChunk], *, llm: LLMProvider
) -> Iterator[AnswerEvent]:
    """Stream the answer to the question from the retrieved chunks, then its sources.

    Raises `LLMError` if the provider fails, possibly after some deltas.
    """
    if not chunks:
        # Nothing to ground an answer on: do not let the model answer from its own knowledge.
        yield AnswerDelta(NOT_FOUND_ANSWER)
        yield AnswerSources([])
        return

    parts: list[str] = []
    for text in llm.stream(build_prompt(question, chunks), system=SYSTEM_PROMPT):
        parts.append(text)
        yield AnswerDelta(text)
    yield AnswerSources(build_sources(chunks, "".join(parts)))
