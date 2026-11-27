import pytest

from app.retrieval.fusion import fuse, rrf_scores
from tests.retrieval.factories import DOCUMENT_ID, candidate


def test_rrf_sums_reciprocal_ranks_across_rankings() -> None:
    scores = dict(rrf_scores([[1, 2, 3], [3, 1]], k=60))

    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[2] == pytest.approx(1 / 62)
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)


def test_chunk_found_by_both_retrievers_beats_a_single_first_place() -> None:
    fused = rrf_scores([[1, 2], [3, 2]], k=60)

    assert fused[0][0] == 2


def test_k_controls_how_much_top_ranks_dominate() -> None:
    # Chunk 1 is first in one ranking; chunk 2 is fourth in both.
    rankings = [[1, 4, 5, 2], [3, 6, 7, 2]]

    assert rrf_scores(rankings, k=1)[0][0] == 1  # 1/2 > 2 * 1/5
    assert rrf_scores(rankings, k=60)[0][0] == 2  # 1/61 < 2 * 1/64


def test_ties_are_broken_by_best_rank_then_chunk_id() -> None:
    # 5 and 7 are both 1st in one list; 9 and 4 both 2nd: equal scores within each pair.
    fused = rrf_scores([[7, 9], [5, 4]], k=60)

    assert [chunk_id for chunk_id, _ in fused] == [5, 7, 4, 9]


def test_duplicates_in_a_ranking_count_once() -> None:
    scores = dict(rrf_scores([[1, 1, 2]], k=60))

    assert scores[1] == pytest.approx(1 / 61)


def test_empty_rankings() -> None:
    assert rrf_scores([], k=60) == []
    assert rrf_scores([[], []], k=60) == []


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError):
        rrf_scores([[1]], k=0)


def test_fuse_keeps_each_retriever_rank_score_and_the_pages() -> None:
    vector = [candidate(1, 0.9), candidate(2, 0.8)]
    fulltext = [candidate(2, 0.3), candidate(3, 0.1)]

    fused = fuse(vector, fulltext, k=60)

    assert [c.chunk_id for c in fused] == [2, 1, 3]
    both, vector_only, fulltext_only = fused
    assert (both.vector_rank, both.vector_similarity) == (2, 0.8)
    assert (both.fulltext_rank, both.fulltext_score) == (1, 0.3)
    assert both.rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert (vector_only.fulltext_rank, vector_only.fulltext_score) == (None, None)
    assert (fulltext_only.vector_rank, fulltext_only.vector_similarity) == (None, None)
    assert both.rerank_score is None
    assert (both.document_id, both.filename, both.page_start, both.page_end) == (
        DOCUMENT_ID,
        "doc.pdf",
        2,
        3,
    )


def test_fuse_with_one_empty_list_keeps_the_other_order() -> None:
    fused = fuse([candidate(4), candidate(2), candidate(9)], [], k=60)

    assert [c.chunk_id for c in fused] == [4, 2, 9]
    assert [c.vector_rank for c in fused] == [1, 2, 3]
