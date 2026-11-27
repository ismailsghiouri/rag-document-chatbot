"""Evaluation metrics. Pure functions: tested without database, model, LLM or network.

Retrieval (questions with an expected page):
- hit rate@k: share of questions for which at least one of the top k chunks is relevant;
- MRR@k: mean of 1 / rank of the first relevant chunk (0 when none is in the top k).
A chunk is relevant when it belongs to the expected document and its page range
[page_start, page_end] contains one of the expected pages.

Generation:
- faithfulness and correctness: means of the judge's scores (see `eval.judge`);
- false refusals: answerable questions the model declined to answer;
- correct refusals: off-topic questions the model declined to answer, as it must.
"""

import re
import unicodedata
import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from app.rag.citations import cited_numbers
from app.rag.prompt import NOT_FOUND_ANSWER
from app.retrieval.types import RetrievedChunk
from eval.judge import JudgeVerdict


@dataclass(frozen=True, slots=True)
class ChunkRef:
    """A retrieved chunk, as recorded in the results."""

    chunk_id: int
    filename: str
    page_start: int
    page_end: int


@dataclass(frozen=True, slots=True)
class GeneratedAnswer:
    answer: str
    abstained: bool
    # None when the answer was not judged (a refusal) or the judge failed.
    verdict: JudgeVerdict | None


@dataclass(frozen=True, slots=True)
class QuestionResult:
    question_id: str
    retrieved: list[ChunkRef]
    # 1-indexed rank of the first relevant chunk, None if none was retrieved.
    relevant_rank: int | None
    # None when generation was skipped (retrieval-only run).
    generation: GeneratedAnswer | None


@dataclass(frozen=True, slots=True)
class OutOfScopeResult:
    question_id: str
    answer: str
    abstained: bool


@dataclass(frozen=True, slots=True)
class ConfigResult:
    name: str
    in_scope: list[QuestionResult]
    out_of_scope: list[OutOfScopeResult]


@dataclass(frozen=True, slots=True)
class Summary:
    questions: int
    hits: int
    mrr: float
    # Generation: all None / 0 for a retrieval-only run.
    answered: int
    false_refusals: int
    faithfulness: float | None
    faithfulness_count: int
    correctness: float | None
    correctness_count: int
    judge_failures: int
    out_of_scope: int
    correct_refusals: int


def is_relevant(chunk: RetrievedChunk, document_id: uuid.UUID, pages: Collection[int]) -> bool:
    return chunk.document_id == document_id and any(
        chunk.page_start <= page <= chunk.page_end for page in pages
    )


def first_relevant_rank(
    chunks: Sequence[RetrievedChunk], document_id: uuid.UUID, pages: Collection[int], *, k: int
) -> int | None:
    """1-indexed rank of the first relevant chunk among the top k, None if there is none."""
    for rank, chunk in enumerate(chunks[:k], start=1):
        if is_relevant(chunk, document_id, pages):
            return rank
    return None


def reciprocal_rank(rank: int | None) -> float:
    return 0.0 if rank is None else 1.0 / rank


# Refusals the model may phrase in its own words (or translate) instead of the exact
# NOT_FOUND_ANSWER. Matched on `_normalize`d text: lowercase, unaccented, straight quotes.
_REFUSALS = [
    re.compile(pattern)
    for pattern in (
        r"\bje ne (?:trouve|sais|dispose|peux)\b[^.]*\bpas\b",
        r"\b(?:aucune|pas d'|pas de cette) information\b",
        r"\bn'(?:apparait|figure|est mentionnee?)\b[^.]*\bpas\b",
        r"\bne (?:contien(?:t|nent)|mentionnen?t?|precisen?t?|fournissen?t?|fournit)\b[^.]*\bpas\b",
        r"\b(?:cannot|can't|could not|couldn't|unable to|do not|don't) (?:find|know|answer)\b",
        r"\b(?:does|do) not (?:contain|mention|provide|include)\b",
        r"\bno information\b",
    )
]


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.replace("’", "'"))  # noqa: RUF001
    stripped = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(stripped.lower().split())


def is_abstention(answer: str, *, source_count: int) -> bool:
    """Whether the answer declines to answer ("je ne trouve pas cette information...").

    An answer citing one of its `source_count` context excerpts is never a refusal: it
    grounded at least part of its content, even if it adds that some detail is missing.
    """
    if cited_numbers(answer, source_count):
        return False
    normalized = _normalize(answer)
    if _normalize(NOT_FOUND_ANSWER).rstrip(".") in normalized:
        return True
    return any(pattern.search(normalized) for pattern in _REFUSALS)


def summarize(result: ConfigResult) -> Summary:
    in_scope = result.in_scope
    generated = [q.generation for q in in_scope if q.generation is not None]
    verdicts = [g.verdict for g in generated if g.verdict is not None]
    false_refusals = sum(g.abstained for g in generated)
    # A refusal of an answerable question gives no information: correctness 0. It is not
    # unfaithful though, so it does not count in the faithfulness mean.
    correctness = [v.correctness for v in verdicts] + [0.0] * false_refusals
    return Summary(
        questions=len(in_scope),
        hits=sum(q.relevant_rank is not None for q in in_scope),
        mrr=_mean([reciprocal_rank(q.relevant_rank) for q in in_scope]) or 0.0,
        answered=len(generated),
        false_refusals=false_refusals,
        faithfulness=_mean([v.faithfulness for v in verdicts]),
        faithfulness_count=len(verdicts),
        correctness=_mean(correctness),
        correctness_count=len(correctness),
        judge_failures=sum(not g.abstained and g.verdict is None for g in generated),
        out_of_scope=len(result.out_of_scope),
        correct_refusals=sum(q.abstained for q in result.out_of_scope),
    )


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None
