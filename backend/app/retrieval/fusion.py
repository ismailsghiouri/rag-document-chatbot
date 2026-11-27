"""Reciprocal Rank Fusion (Cormack et al., 2009).

Each ranking contributes 1 / (k + rank) to the score of the chunks it contains, with 1-indexed
ranks. Only ranks are used: the cosine similarity and ts_rank scores live on different scales
and never need to be normalized against each other. A larger k flattens the gap between the
top ranks and the rest; 60 is the value from the paper.
"""

from collections.abc import Sequence

from app.retrieval.types import Candidate, RetrievedChunk


def rrf_scores(rankings: Sequence[Sequence[int]], *, k: int) -> list[tuple[int, float]]:
    """Fuse rankings of chunk ids into `(chunk_id, score)` pairs, best first.

    Ties are broken by the best rank the chunk reached in any ranking, then by chunk id, so
    the order is deterministic. A chunk listed twice in one ranking counts once, at its best
    rank.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[int, float] = {}
    best_ranks: dict[int, int] = {}
    for ranking in rankings:
        seen: set[int] = set()
        for rank, chunk_id in enumerate(ranking, start=1):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            best_ranks[chunk_id] = min(rank, best_ranks.get(chunk_id, rank))
    return sorted(scores.items(), key=lambda item: (-item[1], best_ranks[item[0]], item[0]))


def fuse(
    vector_hits: Sequence[Candidate], fulltext_hits: Sequence[Candidate], *, k: int
) -> list[RetrievedChunk]:
    """Fuse the vector and full-text results, keeping each retriever's rank and score."""
    vector_ranks = _ranks(vector_hits)
    fulltext_ranks = _ranks(fulltext_hits)
    candidates = {hit.chunk_id: hit for hit in [*fulltext_hits, *vector_hits]}

    fused: list[RetrievedChunk] = []
    for chunk_id, score in rrf_scores(
        [[hit.chunk_id for hit in vector_hits], [hit.chunk_id for hit in fulltext_hits]], k=k
    ):
        candidate = candidates[chunk_id]
        vector = vector_ranks.get(chunk_id)
        fulltext = fulltext_ranks.get(chunk_id)
        fused.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=candidate.document_id,
                filename=candidate.filename,
                content=candidate.content,
                page_start=candidate.page_start,
                page_end=candidate.page_end,
                vector_rank=vector[0] if vector else None,
                vector_similarity=vector[1] if vector else None,
                fulltext_rank=fulltext[0] if fulltext else None,
                fulltext_score=fulltext[1] if fulltext else None,
                rrf_score=score,
            )
        )
    return fused


def _ranks(hits: Sequence[Candidate]) -> dict[int, tuple[int, float]]:
    """chunk_id -> (1-indexed rank, score), keeping the first occurrence of each chunk."""
    ranks: dict[int, tuple[int, float]] = {}
    for rank, hit in enumerate(hits, start=1):
        ranks.setdefault(hit.chunk_id, (rank, hit.score))
    return ranks
