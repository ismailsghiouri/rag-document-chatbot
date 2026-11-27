import sys
import types

import pytest

from app.core.config import Settings
from app.retrieval.reranker import RERANKER_MAX_LENGTH, CrossEncoderReranker, load_reranker, rerank
from tests.fakes import FakeReranker
from tests.retrieval.factories import retrieved


class FakeCrossEncoder:
    """Stands in for a CrossEncoder: scores a pair by the passage length."""

    def __init__(self, name: str = "fake", *, max_length: int | None = None) -> None:
        self.name = name
        self.max_length = max_length
        self.calls: list[tuple[list[tuple[str, str]], int]] = []

    def predict(
        self,
        inputs: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
    ) -> list[float]:
        self.calls.append((inputs, batch_size))
        return [float(len(passage)) for _, passage in inputs]


def test_cross_encoder_scores_query_passage_pairs_in_one_call() -> None:
    model = FakeCrossEncoder()

    scores = CrossEncoderReranker(model, batch_size=4).score("q", ["ab", "abc"])

    assert scores == [2.0, 3.0]
    assert model.calls == [([("q", "ab"), ("q", "abc")], 4)]


def test_no_passages_means_no_model_call() -> None:
    model = FakeCrossEncoder()

    assert CrossEncoderReranker(model).score("q", []) == []
    assert model.calls == []


def test_rerank_orders_by_score_and_records_it() -> None:
    chunks = [retrieved(1, content="x"), retrieved(2, content="x x x"), retrieved(3, content="x x")]

    reranked = rerank("x", chunks, FakeReranker())

    assert [c.chunk_id for c in reranked] == [2, 3, 1]
    assert [c.rerank_score for c in reranked] == [3.0, 2.0, 1.0]
    # The RRF score is kept for debugging.
    assert [c.rrf_score for c in reranked] == [0.01, 0.01, 0.01]


def test_rerank_keeps_rrf_order_on_ties() -> None:
    chunks = [retrieved(5, content="x"), retrieved(1, content="x"), retrieved(3, content="x")]

    assert [c.chunk_id for c in rerank("x", chunks, FakeReranker())] == [5, 1, 3]


def test_rerank_rejects_a_wrong_number_of_scores() -> None:
    class Broken:
        def score(self, query: str, passages: object) -> list[float]:
            return [1.0]

    with pytest.raises(RuntimeError):
        rerank("x", [retrieved(1), retrieved(2)], Broken())


def test_load_reranker_uses_the_configured_model(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[FakeCrossEncoder] = []

    def cross_encoder(name: str, *, max_length: int) -> FakeCrossEncoder:
        model = FakeCrossEncoder(name, max_length=max_length)
        loaded.append(model)
        return model

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = cross_encoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)

    reranker = load_reranker(Settings(_env_file=None, reranker_model="BAAI/bge-reranker-base"))
    reranker.score("q", ["p"])

    (model,) = loaded
    assert (model.name, model.max_length) == ("BAAI/bge-reranker-base", RERANKER_MAX_LENGTH)
    assert model.calls[0][0] == [("q", "p")]
