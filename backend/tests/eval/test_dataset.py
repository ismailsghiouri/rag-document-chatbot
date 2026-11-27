from pathlib import Path

import pytest
from pydantic import ValidationError

from eval.dataset import (
    ChecksumError,
    Dataset,
    EvalDocument,
    fetch_document,
    load_dataset,
    sha256_hex,
)

DATASET = Path(__file__).resolve().parents[2] / "eval" / "dataset.json"


class TestShippedDataset:
    def test_it_is_valid(self) -> None:
        dataset = load_dataset(DATASET)
        assert len(dataset.questions) == 20
        assert len(dataset.documents) in (2, 3)
        assert dataset.out_of_scope

    def test_every_document_has_questions(self) -> None:
        dataset = load_dataset(DATASET)
        assert {q.document for q in dataset.questions} == {d.key for d in dataset.documents}


def document(key: str = "doc", pages: int = 10) -> dict[str, object]:
    return {
        "key": key,
        "filename": f"{key}.pdf",
        "title": key,
        "url": f"https://example.org/{key}.pdf",
        "sha256": "0" * 64,
        "pages": pages,
        "language": "fr",
    }


def question(
    id_: str = "q1", doc: str = "doc", pages: list[int] | None = None
) -> dict[str, object]:
    return {
        "id": id_,
        "document": doc,
        "question": "Question ?",
        "expected_pages": pages if pages is not None else [1],
        "reference_answer": "Réponse.",
    }


class TestValidation:
    def test_unknown_document(self) -> None:
        with pytest.raises(ValidationError, match="unknown document"):
            Dataset.model_validate({"documents": [document()], "questions": [question(doc="x")]})

    def test_page_outside_the_document(self) -> None:
        with pytest.raises(ValidationError, match="outside the document"):
            Dataset.model_validate(
                {"documents": [document(pages=10)], "questions": [question(pages=[11])]}
            )

    def test_duplicate_ids(self) -> None:
        with pytest.raises(ValidationError, match="duplicate id"):
            Dataset.model_validate(
                {
                    "documents": [document()],
                    "questions": [question()],
                    "out_of_scope": [{"id": "q1", "question": "?"}],
                }
            )

    def test_question_needs_an_expected_page(self) -> None:
        with pytest.raises(ValidationError):
            Dataset.model_validate({"documents": [document()], "questions": [question(pages=[])]})


class TestFetch:
    def test_valid_cached_file_is_used_without_download(self, tmp_path: Path) -> None:
        data = b"%PDF-1.5 cached"
        (tmp_path / "doc.pdf").write_bytes(data)
        doc = EvalDocument.model_validate({**document(), "sha256": sha256_hex(data)})
        # example.org is never reached: the cached file matches.
        assert fetch_document(doc, tmp_path) == data

    def test_downloaded_file_with_another_checksum_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class Response:
            content = b"%PDF-1.5 changed upstream"

            def raise_for_status(self) -> None:
                pass

        monkeypatch.setattr("eval.dataset.httpx.get", lambda *args, **kwargs: Response())
        doc = EvalDocument.model_validate(document())
        with pytest.raises(ChecksumError):
            fetch_document(doc, tmp_path)
        assert not (tmp_path / "doc.pdf").exists()
