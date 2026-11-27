"""Markdown report of an evaluation run. Pure functions: the text is built from the results.

The report is meant to be read by people (README, portfolio), hence in French.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from eval.dataset import EvalDocument, EvalQuestion, OutOfScopeQuestion
from eval.metrics import ConfigResult, GeneratedAnswer, Summary, summarize

QUESTION_MAX_LENGTH = 70


@dataclass(frozen=True, slots=True)
class RunInfo:
    date: str
    embedding_model: str
    # None when no configuration used the reranker.
    reranker_model: str | None
    # "provider (model)", None for a retrieval-only run.
    llm: str | None
    judge: str | None
    chunk_size: int
    chunk_overlap: int
    k: int


def render_report(
    info: RunInfo,
    results: Sequence[ConfigResult],
    labels: dict[str, str],
    documents: Sequence[EvalDocument],
    questions: Sequence[EvalQuestion],
    out_of_scope: Sequence[OutOfScopeQuestion],
) -> str:
    """`labels`: display name of each configuration, by `ConfigResult.name`."""
    summaries = [(labels[result.name], summarize(result)) for result in results]
    with_generation = info.llm is not None
    sections = [
        "# Évaluation du pipeline RAG",
        _setup(info, documents, len(questions), len(out_of_scope)),
        "## Résultats",
        _summary_table(summaries, info.k, with_generation),
        _definitions(info.k, with_generation),
        f"## Retrieval par question (rang du premier chunk pertinent dans le top {info.k})",
        _retrieval_table(results, labels, documents, questions),
    ]
    if with_generation:
        sections += [
            "## Réponses par question (F : fidélité, E : exactitude)",
            _answers_table(results, labels, questions),
            "## Questions hors sujet",
            _out_of_scope_table(results, labels, out_of_scope),
        ]
    return "\n\n".join(sections) + "\n"


def _setup(
    info: RunInfo, documents: Sequence[EvalDocument], question_count: int, oos_count: int
) -> str:
    lines = [
        f"- Date : {info.date}",
        f"- Corpus : {len(documents)} documents, {question_count} questions avec page attendue, "
        f"{oos_count} questions hors sujet",
        *(f"  - {document.title} ({document.pages} p.)" for document in documents),
        f"- Embeddings : `{info.embedding_model}`",
        f"- Chunking : {info.chunk_size} tokens, chevauchement {info.chunk_overlap}",
    ]
    if info.reranker_model is not None:
        lines.append(f"- Reranker : `{info.reranker_model}`")
    if info.llm is not None:
        lines.append(f"- LLM : {info.llm} · juge : {info.judge}")
    else:
        lines.append("- Génération non évaluée (`--retrieval-only`)")
    return "\n".join(lines)


def _summary_table(summaries: Sequence[tuple[str, Summary]], k: int, with_generation: bool) -> str:
    header = ["Configuration", f"Hit rate@{k}", f"MRR@{k}"]
    if with_generation:
        header += ["Fidélité", "Exactitude", "Refus à tort", "« Je ne sais pas » hors sujet"]
    rows = []
    for label, summary in summaries:
        row = [label, _ratio(summary.hits, summary.questions), _decimal(summary.mrr, 3)]
        if with_generation:
            row += [
                _mean_cell(summary.faithfulness, summary.faithfulness_count),
                _mean_cell(summary.correctness, summary.correctness_count),
                _ratio(summary.false_refusals, summary.answered),
                _ratio(summary.correct_refusals, summary.out_of_scope),
            ]
        rows.append(row)
    table = _table(header, rows)
    failures = sum(summary.judge_failures for _, summary in summaries)
    if failures:
        table += f"\n\n{failures} réponse(s) non notée(s) : sortie du juge invalide."
    return table


def _definitions(k: int, with_generation: bool) -> str:
    lines = [
        "**Définitions**",
        "",
        f"- *Hit rate@{k}* : part des questions dont au moins un des {k} premiers chunks est "
        "pertinent (bon document, plage de pages contenant une page attendue).",
        f"- *MRR@{k}* : moyenne de 1 / rang du premier chunk pertinent (0 s'il n'est pas dans "
        f"le top {k}).",
    ]
    if with_generation:
        lines += [
            "- *Fidélité* (LLM-as-judge, 0 / 0,5 / 1) : les affirmations de la réponse sont-elles "
            "étayées par les extraits fournis ? Moyenne sur les réponses non refusées (n).",
            "- *Exactitude* (LLM-as-judge, 0 / 0,5 / 1) : la réponse donne-t-elle l'information "
            "de la réponse de référence ? Un refus compte 0.",
            "- *Refus à tort* : questions dont la réponse est dans les documents, auxquelles le "
            "modèle a répondu « je ne sais pas ».",
            "- *« Je ne sais pas » hors sujet* : questions hors sujet auxquelles le modèle a "
            "correctement refusé de répondre.",
        ]
    return "\n".join(lines)


def _retrieval_table(
    results: Sequence[ConfigResult],
    labels: dict[str, str],
    documents: Sequence[EvalDocument],
    questions: Sequence[EvalQuestion],
) -> str:
    filenames = {document.key: document.filename for document in documents}
    ranks = [{q.question_id: q.relevant_rank for q in result.in_scope} for result in results]
    rows = [
        [
            _question_cell(question.id, question.question),
            f"{filenames[question.document]}, p. {', '.join(map(str, question.expected_pages))}",
            *(_rank(by_id[question.id]) for by_id in ranks),
        ]
        for question in questions
    ]
    return _table(["Question", "Attendu", *(labels[r.name] for r in results)], rows)


def _answers_table(
    results: Sequence[ConfigResult], labels: dict[str, str], questions: Sequence[EvalQuestion]
) -> str:
    answers = [{q.question_id: q.generation for q in result.in_scope} for result in results]
    rows = [
        [
            _question_cell(question.id, question.question),
            *(_answer_cell(by_id[question.id]) for by_id in answers),
        ]
        for question in questions
    ]
    return _table(["Question", *(labels[r.name] for r in results)], rows)


def _out_of_scope_table(
    results: Sequence[ConfigResult],
    labels: dict[str, str],
    out_of_scope: Sequence[OutOfScopeQuestion],
) -> str:
    refusals = [{q.question_id: q.abstained for q in result.out_of_scope} for result in results]
    rows = [
        [
            _question_cell(question.id, question.question),
            *("refus ✓" if by_id[question.id] else "a répondu ✗" for by_id in refusals),
        ]
        for question in out_of_scope
    ]
    return _table(["Question", *(labels[r.name] for r in results)], rows)


def _answer_cell(generation: GeneratedAnswer | None) -> str:
    if generation is None:
        return "—"
    if generation.abstained:
        return "refus"
    if generation.verdict is None:
        return "non noté"
    verdict = generation.verdict
    return f"F {_decimal(verdict.faithfulness, 1)} · E {_decimal(verdict.correctness, 1)}"


def _question_cell(question_id: str, question: str) -> str:
    if len(question) > QUESTION_MAX_LENGTH:
        question = question[: QUESTION_MAX_LENGTH - 1].rstrip() + "…"
    return f"`{question_id}` {question}"


def _rank(rank: int | None) -> str:
    return "✗" if rank is None else str(rank)


def _ratio(count: int, total: int) -> str:
    if total == 0:
        return "—"
    return f"{round(100 * count / total)} % ({count}/{total})"


def _mean_cell(value: float | None, count: int) -> str:
    return "—" if value is None else f"{_decimal(value, 2)} (n = {count})"


def _decimal(value: float, digits: int) -> str:
    """French decimal separator: 0,75."""
    text = f"{value:.{digits}f}".replace(".", ",")
    # "1,0" / "0,0" for the judge's discrete scores read better as "1" / "0".
    return text.removesuffix(",0") if digits == 1 else text


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [_row(header), _row(["---"] * len(header))]
    lines += [_row(row) for row in rows]
    return "\n".join(lines)


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"
