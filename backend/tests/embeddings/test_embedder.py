import sys
import types

import pytest

from app.core.config import Settings
from app.db.models import EMBEDDING_DIM
from app.embeddings.embedder import (
    EmbeddingModelError,
    SentenceTransformerEmbedder,
    load_embedder,
)


class FakeModel:
    """Stands in for a SentenceTransformer: records the calls, returns unnormalized rows."""

    def __init__(self, name: str = "fake", dimension: int = EMBEDDING_DIM) -> None:
        self.name = name
        self.dimension = dimension
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        normalize_embeddings: bool,
        convert_to_numpy: bool,
        show_progress_bar: bool,
    ) -> list[list[float]]:
        options: dict[str, object] = {
            "batch_size": batch_size,
            "normalize_embeddings": normalize_embeddings,
        }
        self.calls.append((sentences, options))
        return [[float(i), 0.5] for i in range(len(sentences))]

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension


def _embedder(model: FakeModel, batch_size: int = 8) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        model, query_prefix="query: ", passage_prefix="passage: ", batch_size=batch_size
    )


def test_passages_are_prefixed_and_encoded_in_one_batched_call() -> None:
    model = FakeModel()

    vectors = _embedder(model, batch_size=8).embed_passages(["Premier.", "Second."])

    assert model.calls == [
        (
            ["passage: Premier.", "passage: Second."],
            {"batch_size": 8, "normalize_embeddings": True},
        )
    ]
    assert vectors == [[0.0, 0.5], [1.0, 0.5]]
    assert all(isinstance(x, float) for vector in vectors for x in vector)


def test_query_uses_the_query_prefix() -> None:
    model = FakeModel()

    vector = _embedder(model).embed_query("Quel est le chiffre d'affaires ?")

    assert model.calls[0][0] == ["query: Quel est le chiffre d'affaires ?"]
    assert vector == [0.0, 0.5]


def test_empty_prefixes_leave_texts_unchanged() -> None:
    model = FakeModel()

    SentenceTransformerEmbedder(model).embed_passages(["texte"])

    assert model.calls[0][0] == ["texte"]


def test_no_texts_means_no_model_call() -> None:
    model = FakeModel()

    assert _embedder(model).embed_passages([]) == []
    assert model.calls == []


@pytest.fixture
def fake_sentence_transformers(monkeypatch: pytest.MonkeyPatch) -> list[FakeModel]:
    """Replace the `sentence_transformers` package: nothing is downloaded or imported."""
    loaded: list[FakeModel] = []
    dimensions = {"bon-modele": EMBEDDING_DIM, "grand-modele": 1024}

    def sentence_transformer(name: str) -> FakeModel:
        model = FakeModel(name, dimensions[name])
        loaded.append(model)
        return model

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = sentence_transformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return loaded


def test_load_embedder_uses_the_settings(fake_sentence_transformers: list[FakeModel]) -> None:
    settings = Settings(
        _env_file=None,
        embedding_model="bon-modele",
        embedding_query_prefix="q: ",
        embedding_passage_prefix="p: ",
        embedding_batch_size=4,
    )

    embedder = load_embedder(settings)
    embedder.embed_passages(["x"])

    (model,) = fake_sentence_transformers
    assert model.name == "bon-modele"
    assert model.calls == [(["p: x"], {"batch_size": 4, "normalize_embeddings": True})]
    assert embedder.query_prefix == "q: "


def test_load_embedder_rejects_a_model_of_the_wrong_dimension(
    fake_sentence_transformers: list[FakeModel],
) -> None:
    settings = Settings(_env_file=None, embedding_model="grand-modele")

    with pytest.raises(EmbeddingModelError, match="1024"):
        load_embedder(settings)


def test_default_settings_use_e5_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("EMBEDDING_MODEL", "EMBEDDING_QUERY_PREFIX", "EMBEDDING_PASSAGE_PREFIX"):
        monkeypatch.delenv(name, raising=False)

    settings = Settings(_env_file=None)

    assert "e5" in settings.embedding_model
    assert (settings.embedding_query_prefix, settings.embedding_passage_prefix) == (
        "query: ",
        "passage: ",
    )
