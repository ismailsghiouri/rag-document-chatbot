"""Lexical search: PostgreSQL full-text search ranked by ts_rank.

`plainto_tsquery` and `websearch_to_tsquery` AND all the words together: a natural-language
question then only matches chunks containing every one of its words, which is rarely the case.
The question's words are therefore OR-ed (`build_tsquery`), and ts_rank ranks first the chunks
matching most of them, most often.

ts_rank has no IDF: a frequent word weighs as much as a rare one. Words that carry no meaning
in a question are thus dropped: PostgreSQL's French stop words (by the `french_unaccent`
configuration) and, here, the interrogative words it keeps and English function words.
"""

import re
import unicodedata
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import Text, cast, func, literal, select
from sqlalchemy.dialects.postgresql import REGCONFIG, TSQUERY
from sqlalchemy.orm import Session

from app.db.models import TEXT_SEARCH_CONFIG, Chunk, Document, DocumentStatus
from app.retrieval.types import Candidate

# Letters and digits; apostrophes, hyphens and underscores split words ("l'article" ->
# "l", "article"), like PostgreSQL's parser does.
_WORD = re.compile(r"[^\W_]+")

# Unaccented and lowercase. French: interrogative words, auxiliaries and "les", missing from
# PostgreSQL's French stop words (and "ete": accents are stripped before its stop word
# check). English: the function words of a question.
QUERY_STOPWORDS = frozenset(
    {
        # French
        "les", "quel", "quelle", "quels", "quelles", "lequel", "laquelle", "lesquels", "lesquelles",
        "comment", "combien", "pourquoi", "quand", "ou", "quoi", "peut", "peux",
        "doit", "dois", "faut", "fait", "sont", "ont", "cela", "ceci", "ca", "tout", "tous",
        "toute", "toutes", "ete", "etre", "avoir", "dire", "donner", "donne",
        # English
        "a", "an", "the", "of", "to", "in", "on", "at", "for", "by", "with", "from", "about",
        "and", "or", "is", "are", "was", "were", "be", "been", "do", "does", "did", "can",
        "could", "should", "would", "will", "what", "which", "who", "whom", "whose", "when",
        "where", "why", "how", "this", "that", "these", "those", "it", "its", "there", "me",
        "my", "you", "your", "i", "we", "our", "they", "their", "any", "some",
    }
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class FullTextMatches:
    # The query as PostgreSQL ran it, unaccented and stemmed ("" when nothing was searched).
    query: str
    candidates: list[Candidate]


def build_tsquery(question: str) -> str:
    """Turn a question into a `to_tsquery` expression OR-ing its meaningful words.

    Returns "" when no word is left. Words are quoted, so no character of the question can be
    read as a tsquery operator.
    """
    words: list[str] = []
    seen: set[str] = set()
    for word in _WORD.findall(question.lower()):
        key = _strip_accents(word)
        # Single letters are elided articles or pronouns ("l'", "d'"); numbers are kept.
        if (len(key) < 2 and not key.isdigit()) or key in QUERY_STOPWORDS or key in seen:
            continue
        seen.add(key)
        words.append(word)
    return " | ".join(f"'{word}'" for word in words)


def fulltext_search(
    session: Session,
    expression: str,
    *,
    limit: int,
    document_ids: Sequence[uuid.UUID] | None = None,
) -> FullTextMatches:
    """The `limit` chunks of ready documents best matching a `build_tsquery` expression.

    `document_ids` restricts the search to these documents (None: all of them).
    """
    if not expression:
        return FullTextMatches(query="", candidates=[])

    # Normalized once (unaccent, stemming, stop words), with the configuration that built
    # the indexed tsvectors. Empty if PostgreSQL dropped every word as a stop word.
    config = cast(literal(TEXT_SEARCH_CONFIG), REGCONFIG)
    normalized = session.scalar(select(cast(func.to_tsquery(config, expression), Text)))
    if not normalized:
        return FullTextMatches(query="", candidates=[])

    query = cast(literal(normalized), TSQUERY)
    rank = func.ts_rank(Chunk.content_tsv, query)
    statement = (
        select(
            Chunk.id,
            Chunk.document_id,
            Document.filename,
            Chunk.content,
            Chunk.page_start,
            Chunk.page_end,
            rank.label("rank"),
        )
        .join(Document, Chunk.document_id == Document.id)
        .where(Document.status == DocumentStatus.READY, Chunk.content_tsv.op("@@")(query))
        .order_by(rank.desc(), Chunk.id)
        .limit(limit)
    )
    if document_ids is not None:
        statement = statement.where(Chunk.document_id.in_(document_ids))
    rows = session.execute(statement).all()
    candidates = [
        Candidate(
            chunk_id=row.id,
            document_id=row.document_id,
            filename=row.filename,
            content=row.content,
            page_start=row.page_start,
            page_end=row.page_end,
            score=float(row.rank),
        )
        for row in rows
    ]
    return FullTextMatches(query=normalized, candidates=candidates)


def _strip_accents(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word)
    return "".join(char for char in decomposed if not unicodedata.combining(char))
