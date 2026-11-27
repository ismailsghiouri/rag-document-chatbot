from app.rag.prompt import NOT_FOUND_ANSWER
from eval.dataset import EvalDocument, EvalQuestion, OutOfScopeQuestion
from eval.judge import JudgeVerdict
from eval.metrics import ConfigResult, GeneratedAnswer, OutOfScopeResult, QuestionResult
from eval.report import RunInfo, render_report

LABELS = {"vector": "Vectoriel seul", "hybrid": "Hybride (RRF)"}
DOCUMENTS = [
    EvalDocument(
        key="doc",
        filename="doc.pdf",
        title="Un document",
        url="https://example.org/doc.pdf",
        sha256="0" * 64,
        pages=10,
        language="fr",
    )
]
QUESTIONS = [
    EvalQuestion(
        id=f"q{i}",
        document="doc",
        question=f"Question {i} ?",
        expected_pages=[i, i + 1] if i == 2 else [i],
        reference_answer="R.",
    )
    for i in (1, 2)
]
OUT_OF_SCOPE = [OutOfScopeQuestion(id="oos", question="Capitale de l'Australie ?")]


def info(*, llm: str | None = "gemini (`gemini-2.5-flash`)") -> RunInfo:
    return RunInfo(
        date="2026-10-11 12:00",
        embedding_model="intfloat/multilingual-e5-small",
        reranker_model=None,
        llm=llm,
        judge=None if llm is None else f"{llm}, température 0",
        chunk_size=500,
        chunk_overlap=50,
        k=5,
    )


def verdict(faithfulness: float, correctness: float) -> GeneratedAnswer:
    return GeneratedAnswer(
        answer="R [1].",
        abstained=False,
        verdict=JudgeVerdict(faithfulness=faithfulness, correctness=correctness),
    )


def results(*, with_generation: bool) -> list[ConfigResult]:
    refused = GeneratedAnswer(answer=NOT_FOUND_ANSWER, abstained=True, verdict=None)
    generation = {
        "vector": [verdict(1, 1), refused],
        "hybrid": [verdict(1, 1), verdict(0.5, 1)],
    }
    return [
        ConfigResult(
            name=name,
            in_scope=[
                QuestionResult(
                    question_id="q1",
                    retrieved=[],
                    relevant_rank=1,
                    generation=generation[name][0] if with_generation else None,
                ),
                QuestionResult(
                    question_id="q2",
                    retrieved=[],
                    relevant_rank=None if name == "vector" else 2,
                    generation=generation[name][1] if with_generation else None,
                ),
            ],
            out_of_scope=[
                OutOfScopeResult(question_id="oos", answer="Canberra.", abstained=name == "hybrid")
            ]
            if with_generation
            else [],
        )
        for name in ("vector", "hybrid")
    ]


def render(*, with_generation: bool) -> str:
    return render_report(
        info(llm="gemini (`gemini-2.5-flash`)" if with_generation else None),
        results(with_generation=with_generation),
        LABELS,
        DOCUMENTS,
        QUESTIONS,
        OUT_OF_SCOPE,
    )


def test_summary_table_compares_the_configurations() -> None:
    report = render(with_generation=True)
    assert (
        "| Configuration | Hit rate@5 | MRR@5 | Fidélité | Exactitude | Refus à tort "
        "| « Je ne sais pas » hors sujet |"
    ) in report
    assert "| Vectoriel seul | 50 % (1/2) | 0,500 | 1,00 (n = 1) | 0,50 (n = 2) " in report
    assert "| 50 % (1/2) | 0 % (0/1) |" in report
    assert "| Hybride (RRF) | 100 % (2/2) | 0,750 | 0,75 (n = 2) | 1,00 (n = 2) " in report
    assert "| 0 % (0/2) | 100 % (1/1) |" in report


def test_per_question_tables() -> None:
    report = render(with_generation=True)
    assert "| `q2` Question 2 ? | doc.pdf, p. 2, 3 | ✗ | 2 |" in report
    assert "| `q2` Question 2 ? | refus | F 0,5 · E 1 |" in report
    assert "| `oos` Capitale de l'Australie ? | a répondu ✗ | refus ✓ |" in report


def test_retrieval_only_report_has_no_generation_columns() -> None:
    report = render(with_generation=False)
    assert "| Configuration | Hit rate@5 | MRR@5 |\n" in report
    assert "Fidélité" not in report
    assert "Questions hors sujet" not in report
    assert "Génération non évaluée" in report


def test_pipes_in_questions_are_escaped() -> None:
    question = QUESTIONS[0].model_copy(update={"question": "A | B ?"})
    report = render_report(
        info(llm=None), results(with_generation=False), LABELS, DOCUMENTS,
        [question, QUESTIONS[1]], OUT_OF_SCOPE,
    )  # fmt: skip
    assert "`q1` A \\| B ?" in report
