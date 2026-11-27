import io
import uuid
from collections.abc import Sequence

import pytest

from app.rag.prompt import NOT_FOUND_ANSWER
from app.retrieval.service import SearchParams
from app.retrieval.types import RetrievedChunk
from eval.eval import Pipeline, _use_utf8, generate_answer, retrieve
from tests.fakes import FakeEmbedder, FakeLLM, FakeReranker
from tests.retrieval.factories import candidate, retrieved
from tests.retrieval.test_service import FakeIndex

DOCUMENT_IDS = [uuid.UUID("00000000-0000-0000-0000-0000000000aa")]


def pipeline(reranker: FakeReranker | None = None) -> Pipeline:
    return Pipeline(
        embedder=FakeEmbedder(),
        reranker=reranker,
        params=SearchParams(vector_top_k=20, fulltext_top_k=20, top_k=3, rerank_candidates=10),
        document_ids=DOCUMENT_IDS,
    )


def ids(chunks: Sequence[RetrievedChunk]) -> list[int]:
    return [chunk.chunk_id for chunk in chunks]


def test_vector_config_keeps_the_vector_order_and_ignores_full_text() -> None:
    index = FakeIndex(vector=[candidate(i) for i in [5, 2, 9, 1]], fulltext=[candidate(7)])
    chunks = retrieve("vector", "question", index=index, pipeline=pipeline())
    assert ids(chunks) == [5, 2, 9]
    assert index.fulltext_calls == []
    assert index.vector_calls[0][1] == 3
    assert index.filters == [DOCUMENT_IDS]


def test_hybrid_config_fuses_both_retrievers_without_reranking() -> None:
    reranker = FakeReranker()
    index = FakeIndex(vector=[candidate(i) for i in [5, 2]], fulltext=[candidate(7), candidate(2)])
    chunks = retrieve("hybrid", "question", index=index, pipeline=pipeline(reranker))
    # Chunk 2 is found by both retrievers: first after fusion.
    assert ids(chunks)[0] == 2
    assert set(ids(chunks)) == {2, 5, 7}
    assert reranker.calls == []
    assert index.filters == [DOCUMENT_IDS, DOCUMENT_IDS]


def test_rerank_config_reorders_with_the_cross_encoder() -> None:
    # FakeReranker scores a passage by how many times it contains the query.
    index = FakeIndex(
        vector=[candidate(1, content="a"), candidate(2, content="b"), candidate(3, content="zz")],
        fulltext=[],
    )
    chunks = retrieve("hybrid_rerank", "z", index=index, pipeline=pipeline(FakeReranker()))
    assert ids(chunks)[0] == 3


def test_generate_answer_joins_the_streamed_fragments() -> None:
    llm = FakeLLM(fragments=["Un ", "an [1]."])
    assert generate_answer("Durée ?", [retrieved(1, content="Un an.")], llm) == "Un an [1]."


def test_generate_answer_without_context_refuses_without_calling_the_llm() -> None:
    llm = FakeLLM()
    assert generate_answer("Durée ?", [], llm) == NOT_FOUND_ANSWER
    assert llm.calls == []


@pytest.mark.parametrize("config", ["vector", "hybrid", "hybrid_rerank"])
def test_every_config_returns_at_most_top_k(config: str) -> None:
    index = FakeIndex(vector=[candidate(i) for i in range(1, 10)], fulltext=[candidate(4)])
    assert len(retrieve(config, "q", index=index, pipeline=pipeline(FakeReranker()))) == 3


def test_use_utf8_lets_a_cp1252_console_print_the_report_symbols() -> None:
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252")
    _use_utf8(stream)
    stream.write("✗")
    stream.flush()
    assert buffer.getvalue().decode("utf-8") == "✗"
