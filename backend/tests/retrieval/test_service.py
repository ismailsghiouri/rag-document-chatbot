import uuid
from collections.abc import Sequence

from app.retrieval.fulltext import FullTextMatches
from app.retrieval.service import DocumentFilter, SearchParams, hybrid_search
from app.retrieval.types import Candidate
from tests.fakes import FakeEmbedder, FakeReranker
from tests.retrieval.factories import candidate


class FakeIndex:
    def __init__(
        self, vector: list[Candidate], fulltext: list[Candidate], fulltext_query: str = "q"
    ) -> None:
        self.vector = vector
        self.fulltext = fulltext
        self.fulltext_query = fulltext_query
        self.vector_calls: list[tuple[list[float], int]] = []
        self.fulltext_calls: list[tuple[str, int]] = []
        self.filters: list[DocumentFilter] = []

    def vector_search(
        self, query_embedding: Sequence[float], *, limit: int, document_ids: DocumentFilter
    ) -> list[Candidate]:
        self.vector_calls.append((list(query_embedding), limit))
        self.filters.append(document_ids)
        return self.vector[:limit]

    def fulltext_search(
        self, expression: str, *, limit: int, document_ids: DocumentFilter
    ) -> FullTextMatches:
        self.fulltext_calls.append((expression, limit))
        self.filters.append(document_ids)
        return FullTextMatches(query=self.fulltext_query, candidates=self.fulltext[:limit])


def test_retrievers_get_the_embedded_question_and_the_or_query() -> None:
    embedder = FakeEmbedder()
    index = FakeIndex([], [])

    hybrid_search(
        "  Quelle est la durée du préavis ?  ",
        index=index,
        embedder=embedder,
        reranker=None,
        params=SearchParams(vector_top_k=20, fulltext_top_k=15),
    )

    assert embedder.queries == ["Quelle est la durée du préavis ?"]
    assert index.vector_calls[0][1] == 20
    # "quelle" is dropped here; PostgreSQL's French stop words drop "est", "la" and "du".
    assert index.fulltext_calls == [("'est' | 'la' | 'durée' | 'du' | 'préavis'", 15)]


def test_results_are_fused_and_cut_to_top_k() -> None:
    index = FakeIndex(
        vector=[candidate(i) for i in range(1, 21)],
        fulltext=[candidate(i) for i in [7, 3, 30]],
        fulltext_query="'preavis'",
    )

    result = hybrid_search(
        "préavis",
        index=index,
        embedder=FakeEmbedder(),
        reranker=None,
        params=SearchParams(top_k=5),
    )

    # Found by both retrievers first (3: ranks 3 and 2, beats 7: ranks 7 and 1), then
    # single-list chunks by rank: vector 1st, vector 2nd, full-text 3rd (30) before vector 4th.
    assert [c.chunk_id for c in result.chunks] == [3, 7, 1, 2, 30]
    assert (result.vector_candidates, result.fulltext_candidates) == (20, 3)
    assert result.fulltext_query == "'preavis'"
    assert result.reranked is False
    assert all(c.rerank_score is None for c in result.chunks)


def test_reranker_sees_the_rerank_candidates_and_can_promote_a_low_chunk() -> None:
    # Chunk 12 is 12th after fusion, outside the top 5, but the most relevant.
    vector = [candidate(i) for i in range(1, 21)]
    vector[11] = candidate(12, content="préavis préavis préavis")
    reranker = FakeReranker()

    result = hybrid_search(
        "préavis",
        index=FakeIndex(vector, []),
        embedder=FakeEmbedder(),
        reranker=reranker,
        params=SearchParams(top_k=5, rerank_candidates=15),
    )

    ((query, passages),) = reranker.calls
    assert query == "préavis"
    assert len(passages) == 15
    assert result.reranked is True
    assert len(result.chunks) == 5
    assert result.chunks[0].chunk_id == 12
    assert result.chunks[0].rerank_score == 3.0


def test_nothing_found_skips_the_reranker() -> None:
    reranker = FakeReranker()

    result = hybrid_search(
        "préavis",
        index=FakeIndex([], [], fulltext_query=""),
        embedder=FakeEmbedder(),
        reranker=reranker,
        params=SearchParams(),
    )

    assert result.chunks == []
    assert reranker.calls == []


def test_all_documents_are_searched_by_default() -> None:
    index = FakeIndex([], [])

    hybrid_search(
        "préavis", index=index, embedder=FakeEmbedder(), reranker=None, params=SearchParams()
    )

    assert index.filters == [None, None]


def test_the_document_filter_reaches_both_retrievers() -> None:
    selected = [uuid.uuid4(), uuid.uuid4()]
    index = FakeIndex([], [])

    hybrid_search(
        "préavis",
        index=index,
        embedder=FakeEmbedder(),
        reranker=None,
        params=SearchParams(),
        document_ids=selected,
    )

    assert index.filters == [selected, selected]
