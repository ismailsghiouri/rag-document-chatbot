"""The evaluation dataset: public PDFs, questions with their expected pages, off-topic questions.

The PDFs are not versioned: each one is downloaded once from its public URL into a cache
directory and checked against its SHA-256, so the expected pages always refer to the exact
file the questions were written from.
"""

import hashlib
import logging
from pathlib import Path
from typing import Self

import httpx
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

DOWNLOAD_TIMEOUT_SECONDS = 60.0


class EvalDocument(BaseModel):
    key: str
    filename: str
    title: str
    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pages: int = Field(gt=0)
    language: str


class EvalQuestion(BaseModel):
    id: str
    # `EvalDocument.key` of the document holding the answer.
    document: str
    question: str
    # 1-indexed PDF pages (as stored on the chunks), any of which holds the answer.
    expected_pages: list[int] = Field(min_length=1)
    reference_answer: str


class OutOfScopeQuestion(BaseModel):
    """A question none of the documents answers: the expected answer is a refusal."""

    id: str
    question: str


class Dataset(BaseModel):
    documents: list[EvalDocument] = Field(min_length=1)
    questions: list[EvalQuestion] = Field(min_length=1)
    out_of_scope: list[OutOfScopeQuestion] = []

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        keys = [document.key for document in self.documents]
        filenames = [document.filename for document in self.documents]
        ids = [q.id for q in self.questions] + [q.id for q in self.out_of_scope]
        for name, values in (("document key", keys), ("filename", filenames), ("id", ids)):
            duplicates = sorted({value for value in values if values.count(value) > 1})
            if duplicates:
                raise ValueError(f"duplicate {name}: {', '.join(duplicates)}")

        pages = {document.key: document.pages for document in self.documents}
        for question in self.questions:
            if question.document not in pages:
                raise ValueError(f"{question.id}: unknown document {question.document!r}")
            invalid = [p for p in question.expected_pages if not 1 <= p <= pages[question.document]]
            if invalid:
                raise ValueError(f"{question.id}: pages {invalid} outside the document")
        return self

    def document(self, key: str) -> EvalDocument:
        return next(document for document in self.documents if document.key == key)


def load_dataset(path: Path) -> Dataset:
    return Dataset.model_validate_json(path.read_bytes())


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ChecksumError(RuntimeError):
    """A PDF differs from the one the questions were written from."""


def fetch_document(document: EvalDocument, cache_dir: Path) -> bytes:
    """The PDF bytes, from the cache or else downloaded; raises `ChecksumError` on mismatch."""
    path = cache_dir / document.filename
    if path.is_file():
        data = path.read_bytes()
        if sha256_hex(data) == document.sha256:
            return data
        logger.warning("Cached %s has an unexpected checksum: downloading it again", path)

    logger.info("Downloading %s", document.url)
    response = httpx.get(
        document.url,
        follow_redirects=True,
        timeout=DOWNLOAD_TIMEOUT_SECONDS,
        # Some public sites reject clients without a browser-like user agent.
        headers={"User-Agent": "Mozilla/5.0 (rag-chatbot-eval)"},
    )
    response.raise_for_status()
    data = response.content
    checksum = sha256_hex(data)
    if checksum != document.sha256:
        raise ChecksumError(
            f"{document.url} has SHA-256 {checksum}, expected {document.sha256}: the file "
            "changed upstream, so the expected pages of its questions must be checked again"
        )
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data
