import dataclasses
import uuid

import pytest

from app.rag.prompt import NOT_FOUND_ANSWER
from app.retrieval.types import RetrievedChunk
from eval.judge import JudgeVerdict
from eval.metrics import (
    ConfigResult,
    GeneratedAnswer,
    OutOfScopeResult,
    QuestionResult,
    first_relevant_rank,
    is_abstention,
    is_relevant,
    reciprocal_rank,
    summarize,
)
from tests.retrieval.factories import DOCUMENT_ID, retrieved

OTHER_DOCUMENT = uuid.UUID("00000000-0000-0000-0000-000000000002")


def chunk_on(
    page_start: int, page_end: int | None = None, *, document_id: uuid.UUID = DOCUMENT_ID
) -> RetrievedChunk:
    return dataclasses.replace(
        retrieved(page_start),
        document_id=document_id,
        page_start=page_start,
        page_end=page_end if page_end is not None else page_start,
    )


class TestRelevance:
    def test_chunk_on_an_expected_page_is_relevant(self) -> None:
        assert is_relevant(chunk_on(4), DOCUMENT_ID, [4])

    def test_chunk_spanning_an_expected_page_is_relevant(self) -> None:
        assert is_relevant(chunk_on(3, 5), DOCUMENT_ID, [4])

    def test_any_expected_page_matches(self) -> None:
        assert is_relevant(chunk_on(8), DOCUMENT_ID, [1, 8])

    def test_other_page_is_not_relevant(self) -> None:
        assert not is_relevant(chunk_on(5, 6), DOCUMENT_ID, [4])

    def test_same_page_of_another_document_is_not_relevant(self) -> None:
        assert not is_relevant(chunk_on(4, document_id=OTHER_DOCUMENT), DOCUMENT_ID, [4])


class TestRanks:
    def test_rank_of_the_first_relevant_chunk(self) -> None:
        chunks = [chunk_on(1), chunk_on(7), chunk_on(4), chunk_on(4)]
        assert first_relevant_rank(chunks, DOCUMENT_ID, [4], k=5) == 3

    def test_no_relevant_chunk(self) -> None:
        assert first_relevant_rank([chunk_on(1), chunk_on(2)], DOCUMENT_ID, [4], k=5) is None

    def test_chunks_beyond_k_are_ignored(self) -> None:
        chunks = [chunk_on(page) for page in range(1, 7)]
        assert first_relevant_rank(chunks, DOCUMENT_ID, [6], k=5) is None
        assert first_relevant_rank(chunks, DOCUMENT_ID, [5], k=5) == 5

    @pytest.mark.parametrize(("rank", "expected"), [(1, 1.0), (2, 0.5), (4, 0.25), (None, 0.0)])
    def test_reciprocal_rank(self, rank: int | None, expected: float) -> None:
        assert reciprocal_rank(rank) == expected


class TestAbstention:
    def test_the_prompt_refusal_sentence(self) -> None:
        assert is_abstention(NOT_FOUND_ANSWER, source_count=5)

    def test_refusal_sentence_with_other_quotes_and_case(self) -> None:
        answer = "« je ne trouve pas cette information dans vos documents »"
        assert is_abstention(answer, source_count=5)

    @pytest.mark.parametrize(
        "answer",
        [
            "Je ne sais pas.",
            "Les documents fournis ne contiennent pas cette information.",
            "Cette information n'apparaît pas dans les extraits.",
            "Le contexte ne mentionne pas le prix de la licence.",
            "I cannot find this information in your documents.",
            "The provided context does not mention the World Cup.",
        ],
    )
    def test_reworded_refusals(self, answer: str) -> None:
        assert is_abstention(answer, source_count=5)

    @pytest.mark.parametrize(
        "answer",
        [
            "Les journaux doivent être conservés au moins un an [2].",
            "Le Transformer utilise 8 têtes d'attention.",
            "",
        ],
    )
    def test_answers_are_not_refusals(self, answer: str) -> None:
        assert not is_abstention(answer, source_count=5)

    def test_a_cited_answer_noting_a_missing_detail_is_not_a_refusal(self) -> None:
        answer = "Il faut 12 caractères [1]. Le document ne précise pas la durée de validité."
        assert not is_abstention(answer, source_count=5)

    def test_a_citation_outside_the_context_does_not_count(self) -> None:
        assert is_abstention("Je ne sais pas [9].", source_count=5)


def answered(faithfulness: float, correctness: float) -> GeneratedAnswer:
    verdict = JudgeVerdict(faithfulness=faithfulness, correctness=correctness)
    return GeneratedAnswer(answer="Réponse [1].", abstained=False, verdict=verdict)


REFUSED = GeneratedAnswer(answer=NOT_FOUND_ANSWER, abstained=True, verdict=None)
UNRATED = GeneratedAnswer(answer="Réponse [1].", abstained=False, verdict=None)


def question(rank: int | None, generation: GeneratedAnswer | None = None) -> QuestionResult:
    return QuestionResult(question_id="q", retrieved=[], relevant_rank=rank, generation=generation)


class TestSummarize:
    def test_retrieval_metrics(self) -> None:
        result = ConfigResult(
            name="hybrid",
            in_scope=[question(1), question(2), question(None), question(4)],
            out_of_scope=[],
        )
        summary = summarize(result)
        assert (summary.questions, summary.hits) == (4, 3)
        assert summary.mrr == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)

    def test_retrieval_only_run_has_no_generation_metrics(self) -> None:
        summary = summarize(ConfigResult(name="vector", in_scope=[question(1)], out_of_scope=[]))
        assert summary.answered == 0
        assert summary.faithfulness is None
        assert summary.correctness is None

    def test_generation_metrics(self) -> None:
        result = ConfigResult(
            name="hybrid",
            in_scope=[
                question(1, answered(1.0, 1.0)),
                question(1, answered(0.5, 0.5)),
                question(None, REFUSED),
                question(2, UNRATED),
            ],
            out_of_scope=[
                OutOfScopeResult(question_id="o1", answer=NOT_FOUND_ANSWER, abstained=True),
                OutOfScopeResult(question_id="o2", answer="Canberra.", abstained=False),
            ],
        )
        summary = summarize(result)
        assert summary.answered == 4
        assert summary.false_refusals == 1
        assert summary.judge_failures == 1
        # Refusals are not judged for faithfulness...
        assert (summary.faithfulness, summary.faithfulness_count) == (0.75, 2)
        # ...but count as incorrect.
        assert summary.correctness == pytest.approx(1.5 / 3)
        assert summary.correctness_count == 3
        assert (summary.out_of_scope, summary.correct_refusals) == (2, 1)
