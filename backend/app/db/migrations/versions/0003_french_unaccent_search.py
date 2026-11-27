"""Full-text search in French, ignoring accents.

`unaccent()` is not IMMUTABLE, so it cannot be called in the generated `content_tsv` column.
Instead, a text search configuration copies `french` and runs the `unaccent` dictionary
before the French stemmer: `to_tsvector('french_unaccent', ...)` is immutable, and queries
built with the same configuration are unaccented and stemmed the same way.

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Frozen here on purpose: a migration must not change when app constants change.
TEXT_SEARCH_CONFIG = "french_unaccent"
PREVIOUS_TEXT_SEARCH_CONFIG = "simple"


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS unaccent")
    op.execute(f"CREATE TEXT SEARCH CONFIGURATION {TEXT_SEARCH_CONFIG} (COPY = french)")
    # Only the token types that may contain non-ASCII letters need unaccenting; the
    # ascii* ones keep the plain French stemmer copied from `french`.
    op.execute(
        f"ALTER TEXT SEARCH CONFIGURATION {TEXT_SEARCH_CONFIG} "
        "ALTER MAPPING FOR hword, hword_part, word WITH unaccent, french_stem"
    )
    # Recreating the generated column recomputes it for the chunks already stored.
    _replace_tsvector_column(TEXT_SEARCH_CONFIG)


def downgrade() -> None:
    _replace_tsvector_column(PREVIOUS_TEXT_SEARCH_CONFIG)
    op.execute(f"DROP TEXT SEARCH CONFIGURATION {TEXT_SEARCH_CONFIG}")
    # The `unaccent` extension is left installed: other database objects may rely on it.


def _replace_tsvector_column(config: str) -> None:
    op.drop_index("ix_chunks_content_tsv_gin", table_name="chunks")
    op.drop_column("chunks", "content_tsv")
    op.add_column(
        "chunks",
        sa.Column(
            "content_tsv",
            postgresql.TSVECTOR(),
            sa.Computed(f"to_tsvector('{config}', content)", persisted=True),
        ),
    )
    op.create_index("ix_chunks_content_tsv_gin", "chunks", ["content_tsv"], postgresql_using="gin")
