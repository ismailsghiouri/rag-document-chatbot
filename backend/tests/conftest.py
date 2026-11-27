import pytest
from fastapi import FastAPI

from app.main import create_app
from tests.fakes import FakeEmbedder, FakeLLM, FakeReranker
from tests.pdf_utils import SAMPLE_PDF


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def sample_pdf() -> bytes:
    return SAMPLE_PDF.read_bytes()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def api(fake_embedder: FakeEmbedder, fake_llm: FakeLLM) -> FastAPI:
    """The app with fake models: starting it neither loads a model nor needs a database."""
    return create_app(
        embedder_factory=lambda _: fake_embedder,
        reranker_factory=lambda _: FakeReranker(),
        llm_factory=lambda _: fake_llm,
        recover_interrupted=False,
    )
