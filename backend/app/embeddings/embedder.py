"""Embedding model wrapper. The rest of the code only depends on the `Embedder` protocol.

Asymmetric models such as E5 are trained with a prefix telling questions ("query: ") from
indexed texts ("passage: "): omitting them noticeably degrades retrieval, so the prefixes
are added here, in one place, and never by the callers.
"""

import logging
from collections.abc import Iterable, Sequence
from typing import Protocol

from app.core.config import Settings
from app.db.models import EMBEDDING_DIM

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts to be indexed (chunks)."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question, to be compared with the passages."""
        ...


class EncoderModel(Protocol):
    """The subset of `sentence_transformers.SentenceTransformer` used here."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> Iterable[Iterable[float]]: ...


class EmbeddingModelError(RuntimeError):
    """Raised at startup when the configured model cannot be used with the database."""


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model: EncoderModel,
        *,
        query_prefix: str = "",
        passage_prefix: str = "",
        batch_size: int = 32,
    ) -> None:
        self._model = model
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode([self.passage_prefix + text for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._encode([self.query_prefix + text])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # The model runs `batch_size` texts per forward pass. Normalized vectors: cosine
        # distance in pgvector then equals 1 - dot product.
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in vector] for vector in vectors]


def load_embedder(settings: Settings) -> SentenceTransformerEmbedder:
    """Load the model (downloaded on first use). Meant to be called once, at startup."""
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model %s", settings.embedding_model)
    model = SentenceTransformer(settings.embedding_model)
    dimension = model.get_sentence_embedding_dimension()
    if dimension != EMBEDDING_DIM:
        raise EmbeddingModelError(
            f"{settings.embedding_model} produces vectors of dimension {dimension}, "
            f"the database expects {EMBEDDING_DIM}: changing EMBEDDING_MODEL requires a "
            "migration and a re-indexing"
        )
    return SentenceTransformerEmbedder(
        model,
        query_prefix=settings.embedding_query_prefix,
        passage_prefix=settings.embedding_passage_prefix,
        batch_size=settings.embedding_batch_size,
    )
