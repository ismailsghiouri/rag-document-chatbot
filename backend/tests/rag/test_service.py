import pytest

from app.db.models import DocumentStatus
from app.llm.base import LLMError
from app.rag.prompt import NOT_FOUND_ANSWER, SYSTEM_PROMPT, build_prompt
from app.rag.service import (
    AnswerDelta,
    AnswerSources,
    NoDocumentsError,
    answer_question,
    ensure_documents_ready,
)
from tests.fakes import FakeLLM
from tests.rag.factories import chunk

CHUNKS = [chunk(10, "Le préavis est de trois mois.", page_start=4), chunk(11, "Autre.")]


def test_answer_streams_the_llm_fragments_then_the_sources() -> None:
    llm = FakeLLM(["Trois mois", " [1]."])

    events = list(answer_question("Quel préavis ?", CHUNKS, llm=llm))

    assert events[:2] == [AnswerDelta("Trois mois"), AnswerDelta(" [1].")]
    last = events[2]
    assert isinstance(last, AnswerSources)
    assert [(s.number, s.chunk_id, s.page_start, s.cited) for s in last.sources] == [
        (1, 10, 4, True),
        (2, 11, 1, False),
    ]
    assert llm.calls == [(build_prompt("Quel préavis ?", CHUNKS), SYSTEM_PROMPT)]


def test_answer_without_chunks_refuses_without_calling_the_llm() -> None:
    llm = FakeLLM()

    events = list(answer_question("Quel préavis ?", [], llm=llm))

    assert events == [AnswerDelta(NOT_FOUND_ANSWER), AnswerSources([])]
    assert llm.calls == []


def test_answer_propagates_llm_errors_after_the_fragments_already_sent() -> None:
    events = answer_question("q", CHUNKS, llm=FakeLLM(["début"], fail_at=1))

    assert next(events) == AnswerDelta("début")
    with pytest.raises(LLMError):
        next(events)


def test_ready_documents_can_be_searched() -> None:
    ensure_documents_ready({DocumentStatus.READY: 1, DocumentStatus.PROCESSING: 2})


@pytest.mark.parametrize(
    ("counts", "indexing"),
    [
        ({}, False),
        ({DocumentStatus.ERROR: 2}, False),
        ({DocumentStatus.PROCESSING: 1, DocumentStatus.ERROR: 1}, True),
    ],
)
def test_no_ready_document_is_refused(counts: dict[DocumentStatus, int], indexing: bool) -> None:
    with pytest.raises(NoDocumentsError) as exc_info:
        ensure_documents_ready(counts)

    assert exc_info.value.indexing is indexing
