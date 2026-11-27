"""Evaluate the RAG pipeline on a fixed dataset and compare retrieval configurations.

    python -m eval.eval                    # from backend/: needs postgres and an LLM provider
    python -m eval.eval --retrieval-only   # hit rate / MRR only, no LLM call

    PDFs ─ download + checksum ─ index (current CHUNK_* settings) ─┐
    for each configuration (vector | hybrid | hybrid + reranking): ┘
        every question ─ top k chunks ─ hit rate@k, MRR@k
                                      └─ answer (RAG prompt) ─ LLM-as-judge, refusal check
    ─ results/results.md (comparison table) + results/details.json (every answer)

The documents are indexed under their own ids and every search is restricted to them, so the
documents uploaded through the app never interfere; they are deleted at the end of the run.
"""

import argparse
import functools
import io
import json
import logging
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import Document, DocumentStatus
from app.db.session import get_sessionmaker
from app.embeddings.embedder import Embedder, load_embedder
from app.ingestion.service import create_documents, delete_document, index_document, parse_pdf
from app.llm.base import LLMError, LLMProvider
from app.llm.factory import create_llm_provider
from app.rag.service import AnswerDelta, answer_question
from app.retrieval.fusion import fuse
from app.retrieval.reranker import Reranker, load_reranker
from app.retrieval.service import ChunkIndex, PostgresChunkIndex, SearchParams, hybrid_search
from app.retrieval.types import RetrievedChunk
from eval.dataset import Dataset, EvalDocument, fetch_document, load_dataset
from eval.judge import JudgeOutputError, JudgeVerdict, judge_answer
from eval.metrics import (
    ChunkRef,
    ConfigResult,
    GeneratedAnswer,
    OutOfScopeResult,
    QuestionResult,
    first_relevant_rank,
    is_abstention,
)
from eval.report import RunInfo, render_report

logger = logging.getLogger("eval")

EVAL_DIR = Path(__file__).resolve().parent
# Chunks retrieved per question, and the cutoff of hit rate@k and MRR@k.
K = 5
LLM_ATTEMPTS = 4
LLM_RETRY_DELAY_SECONDS = 15.0

# Display names, in the order of the report.
CONFIGS = {
    "vector": "Vectoriel seul",
    "hybrid": "Hybride (RRF)",
    "hybrid_rerank": "Hybride + reranking",
}

SessionFactory = Callable[[], Session]
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Pipeline:
    """The models and parameters shared by every configuration."""

    embedder: Embedder
    reranker: Reranker | None
    params: SearchParams
    document_ids: list[uuid.UUID]


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # One INFO line per HTTP request otherwise.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = get_settings()
    dataset = load_dataset(args.dataset)
    configs: list[str] = args.configs
    pdfs = [(document, fetch_document(document, args.pdf_dir)) for document in dataset.documents]

    llm = judge = None
    judge_settings = settings
    if not args.retrieval_only:
        # Created first: a missing API key fails before minutes of indexing.
        llm = create_llm_provider(settings)
        # Temperature 0: grading must be as reproducible as the provider allows.
        judge_settings = settings.model_copy(
            update={
                "llm_temperature": 0.0,
                "llm_provider": args.judge_provider or settings.llm_provider,
            }
        )
        judge = create_llm_provider(judge_settings)

    embedder = load_embedder(settings)
    reranker = load_reranker(settings) if "hybrid_rerank" in configs else None
    session_factory: SessionFactory = get_sessionmaker()

    with indexed_documents(
        session_factory, embedder, settings, pdfs, keep=args.keep_documents
    ) as document_ids:
        pipeline = Pipeline(
            embedder=embedder,
            reranker=reranker,
            # rerank_candidates >= top_k is checked by the settings for RETRIEVAL_TOP_K only.
            params=replace(
                SearchParams.from_settings(settings),
                top_k=K,
                rerank_candidates=max(settings.rerank_candidates, K),
            ),
            document_ids=list(document_ids.values()),
        )
        results = [
            evaluate_config(
                config,
                dataset,
                document_ids,
                pipeline,
                session_factory=session_factory,
                llm=llm,
                judge=judge,
                pause=args.llm_pause,
            )
            for config in configs
        ]

    info = RunInfo(
        date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model if reranker is not None else None,
        llm=None if llm is None else _llm_name(settings),
        judge=None if judge is None else f"{_llm_name(judge_settings)}, température 0",
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        k=K,
    )
    report = render_report(
        info, results, CONFIGS, dataset.documents, dataset.questions, dataset.out_of_scope
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "results.md"
    report_path.write_text(report, encoding="utf-8")
    details = {"run": asdict(info), "results": [asdict(result) for result in results]}
    (args.output_dir / "details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8"
    )
    _use_utf8(sys.stdout)
    print(report)
    logger.info("Report written to %s", report_path)
    return 0


@contextmanager
def indexed_documents(
    session_factory: SessionFactory,
    embedder: Embedder,
    settings: Settings,
    pdfs: Sequence[tuple[EvalDocument, bytes]],
    *,
    keep: bool,
) -> Iterator[dict[str, uuid.UUID]]:
    """Index the PDFs as new documents; yields their ids by dataset key, then deletes them."""
    ids: dict[str, uuid.UUID] = {}
    try:
        for document, data in pdfs:
            parsed = parse_pdf(
                document.filename,
                data,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            if parsed.page_count != document.pages:
                raise RuntimeError(
                    f"{document.filename}: {parsed.page_count} pages, dataset says {document.pages}"
                )
            with session_factory() as session:
                [row] = create_documents(session, [parsed])
            ids[document.key] = row.id
            logger.info("Indexing %s (%d chunks)", document.filename, len(parsed.chunks))
            # Never raises: a failure is recorded on the document.
            index_document(session_factory, embedder, row.id, parsed.chunks)
            with session_factory() as session:
                indexed = session.get(Document, row.id)
                if indexed is None or indexed.status != DocumentStatus.READY:
                    raise RuntimeError(f"indexing of {document.filename} failed (see the logs)")
        yield ids
    finally:
        if keep:
            logger.info("Keeping the evaluation documents: %s", ", ".join(map(str, ids.values())))
        else:
            with session_factory() as session:
                for document_id in ids.values():
                    delete_document(session, document_id)


def evaluate_config(
    config: str,
    dataset: Dataset,
    document_ids: dict[str, uuid.UUID],
    pipeline: Pipeline,
    *,
    session_factory: SessionFactory,
    llm: LLMProvider | None,
    judge: LLMProvider | None,
    pause: float,
) -> ConfigResult:
    """Run every question through one retrieval configuration, and through the LLM if any."""
    logger.info("Configuration %r: retrieval", config)
    # All the searches first, in one short session: none stays open during LLM calls.
    with session_factory() as session:
        index = PostgresChunkIndex(session)
        questions = [(q.id, q.question) for q in dataset.questions] + [
            (q.id, q.question) for q in dataset.out_of_scope
        ]
        chunks = {
            question_id: retrieve(config, text, index=index, pipeline=pipeline)
            for question_id, text in questions
        }

    in_scope = []
    for question in dataset.questions:
        retrieved = chunks[question.id]
        generation = None
        if llm is not None and judge is not None:
            logger.info("Configuration %r: answering %s", config, question.id)
            answer = _call_llm(
                functools.partial(generate_answer, question.question, retrieved, llm), pause
            )
            abstained = is_abstention(answer, source_count=len(retrieved))
            verdict = None
            if not abstained:
                verdict = _judge(
                    question.question, question.reference_answer, answer, retrieved, judge, pause
                )
            generation = GeneratedAnswer(answer=answer, abstained=abstained, verdict=verdict)
        in_scope.append(
            QuestionResult(
                question_id=question.id,
                retrieved=[_ref(chunk) for chunk in retrieved],
                relevant_rank=first_relevant_rank(
                    retrieved, document_ids[question.document], question.expected_pages, k=K
                ),
                generation=generation,
            )
        )

    out_of_scope = []
    if llm is not None:
        for oos in dataset.out_of_scope:
            logger.info("Configuration %r: answering %s", config, oos.id)
            retrieved = chunks[oos.id]
            answer = _call_llm(
                functools.partial(generate_answer, oos.question, retrieved, llm), pause
            )
            out_of_scope.append(
                OutOfScopeResult(
                    question_id=oos.id,
                    answer=answer,
                    abstained=is_abstention(answer, source_count=len(retrieved)),
                )
            )
    return ConfigResult(name=config, in_scope=in_scope, out_of_scope=out_of_scope)


def retrieve(
    config: str, question: str, *, index: ChunkIndex, pipeline: Pipeline
) -> list[RetrievedChunk]:
    params = pipeline.params
    if config == "vector":
        hits = index.vector_search(
            pipeline.embedder.embed_query(question.strip()),
            limit=params.top_k,
            document_ids=pipeline.document_ids,
        )
        # RRF over a single ranking keeps its order: this only turns the candidates into
        # the RetrievedChunk objects the prompt is built from.
        return fuse(hits, [], k=params.rrf_k)
    return hybrid_search(
        question,
        index=index,
        embedder=pipeline.embedder,
        reranker=pipeline.reranker if config == "hybrid_rerank" else None,
        params=params,
        document_ids=pipeline.document_ids,
    ).chunks


def generate_answer(question: str, chunks: Sequence[RetrievedChunk], llm: LLMProvider) -> str:
    """The answer the app would stream, with the same prompt."""
    events = answer_question(question, chunks, llm=llm)
    return "".join(event.text for event in events if isinstance(event, AnswerDelta))


def _judge(
    question: str,
    reference_answer: str,
    answer: str,
    chunks: Sequence[RetrievedChunk],
    judge: LLMProvider,
    pause: float,
) -> JudgeVerdict | None:
    try:
        return _call_llm(
            functools.partial(judge_answer, question, reference_answer, answer, chunks, llm=judge),
            pause,
        )
    except JudgeOutputError as exc:
        # Reported as unrated rather than aborting a run of a hundred LLM calls.
        logger.warning("Unusable judge output: %s", exc)
        return None


def _call_llm(call: Callable[[], T], pause: float) -> T:
    """Run an LLM call, retrying on provider errors (rate limits of free API tiers)."""
    for attempt in range(1, LLM_ATTEMPTS + 1):
        if pause:
            time.sleep(pause)
        try:
            return call()
        except LLMError as exc:
            if attempt == LLM_ATTEMPTS:
                raise
            delay = LLM_RETRY_DELAY_SECONDS * attempt
            logger.warning("LLM call failed (%s), retrying in %.0f s", exc, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")


def _use_utf8(stream: object) -> None:
    """Switch a console stream to UTF-8: the report's symbols (✗) do not exist in cp1252,
    the default encoding of the Windows console."""
    if isinstance(stream, io.TextIOWrapper):
        stream.reconfigure(encoding="utf-8")


def _ref(chunk: RetrievedChunk) -> ChunkRef:
    return ChunkRef(
        chunk_id=chunk.chunk_id,
        filename=chunk.filename,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
    )


def _llm_name(settings: Settings) -> str:
    model = settings.gemini_model if settings.llm_provider == "gemini" else settings.ollama_model
    return f"{settings.llm_provider} (`{model}`)"


def _json_default(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m eval.eval",
        description="Evaluate retrieval and answers of the RAG pipeline.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=list(CONFIGS),
        default=list(CONFIGS),
        help="retrieval configurations to compare (default: all)",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="only measure hit rate and MRR: no answer generation, no LLM call",
    )
    parser.add_argument(
        "--judge-provider",
        choices=["gemini", "ollama"],
        help="LLM provider of the judge (default: LLM_PROVIDER)",
    )
    parser.add_argument(
        "--llm-pause",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="wait before each LLM call, to stay under a rate limit (e.g. 6 for 10 requests/min)",
    )
    parser.add_argument(
        "--keep-documents",
        action="store_true",
        help="do not delete the indexed evaluation documents at the end",
    )
    parser.add_argument("--dataset", type=Path, default=EVAL_DIR / "dataset.json")
    parser.add_argument("--pdf-dir", type=Path, default=EVAL_DIR / "pdfs")
    parser.add_argument("--output-dir", type=Path, default=EVAL_DIR / "results")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
