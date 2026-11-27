from collections.abc import Iterator, Sequence

from app.db.models import EMBEDDING_DIM
from app.llm.base import LLMError


class FakeEmbedder:
    """Deterministic embedder: no model download, vectors of the database dimension."""

    def __init__(self, dimension: int = EMBEDDING_DIM) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []
        self.queries: list[str] = []

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(i + 1)] + [0.0] * (self.dimension - 1) for i in range(len(texts))]

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return [1.0] + [0.0] * (self.dimension - 1)


class FakeReranker:
    """Scores a passage by how many times it contains the query (no model download)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append((query, list(passages)))
        return [float(passage.count(query)) for passage in passages]


class FakeLLM:
    """Streams the given fragments; raises `LLMError` before fragment `fail_at` if set.

    `generate` (used to rewrite questions) returns `generated`, or raises `LLMError` if
    `generate_fails`; its calls are recorded apart from the streamed ones.
    """

    def __init__(
        self,
        fragments: Sequence[str] = ("Réponse", " [1]."),
        *,
        fail_at: int | None = None,
        generated: str = "Question autonome ?",
        generate_fails: bool = False,
    ) -> None:
        self.fragments = list(fragments)
        self.fail_at = fail_at
        self.generated = generated
        self.generate_fails = generate_fails
        self.calls: list[tuple[str, str | None]] = []
        self.generate_calls: list[tuple[str, str | None]] = []

    def generate(self, prompt: str, *, system: str | None = None) -> str:
        self.generate_calls.append((prompt, system))
        if self.generate_fails:
            raise LLMError("fake failure")
        return self.generated

    def stream(self, prompt: str, *, system: str | None = None) -> Iterator[str]:
        self.calls.append((prompt, system))
        for index, fragment in enumerate(self.fragments):
            if index == self.fail_at:
                raise LLMError("fake failure")
            yield fragment
        if self.fail_at == len(self.fragments):
            raise LLMError("fake failure")
