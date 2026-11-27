"""Optional cross-encoder reranking of the fused candidates.

Unlike the bi-encoder used for retrieval, which embeds the question and each chunk
separately, a cross-encoder reads the question and a chunk together: it is far more accurate,
but costs one forward pass per chunk. It therefore only rescores the few best RRF candidates.
The rest of the code only depends on the `Reranker` protocol.
"""

import dataclasses
import logging
from collections.abc import Iterable, Sequence
from typing import Protocol

from app.core.config import Settings
from app.retrieval.types import RetrievedChunk

logger = logging.getLogger(__name__)

# Tokens per (question, chunk) pair. Chunks are about 500 tokens: longer pairs are truncated
# rather than paying for bge-reranker-v2-m3's 8192-token window on CPU.
RERANKER_MAX_LENGTH = 512


class Reranker(Protocol):
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance of each passage to the query (higher is better)."""
        ...


class CrossEncoderModel(Protocol):
    """The subset of `sentence_transformers.CrossEncoder` used here."""

    def predict(
        self,
        inputs: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
    ) -> Iterable[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: CrossEncoderModel, *, batch_size: int = 16) -> None:
        self._model = model
        self.batch_size = batch_size

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        scores = self._model.predict(
            [(query, passage) for passage in passages],
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(score) for score in scores]


def rerank(
    query: str, chunks: Sequence[RetrievedChunk], reranker: Reranker
) -> list[RetrievedChunk]:
    """Reorder the chunks by cross-encoder score; equal scores keep their RRF order."""
    scores = reranker.score(query, [chunk.content for chunk in chunks])
    if len(scores) != len(chunks):
        raise RuntimeError(f"reranker returned {len(scores)} scores for {len(chunks)} chunks")
    # sorted() is stable: ties stay in RRF order.
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    return [dataclasses.replace(chunks[i], rerank_score=scores[i]) for i in order]


def load_reranker(settings: Settings) -> CrossEncoderReranker:
    """Load the model (downloaded on first use). Meant to be called once, at startup."""
    from sentence_transformers import CrossEncoder

    logger.info("Loading reranker model %s", settings.reranker_model)
    model = CrossEncoder(settings.reranker_model, max_length=RERANKER_MAX_LENGTH)
    return CrossEncoderReranker(model)
