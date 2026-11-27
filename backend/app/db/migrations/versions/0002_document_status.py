"""Document indexing status, for background ingestion.

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Documents stored before this migration were indexed synchronously: they are ready.
    op.add_column(
        "documents",
        sa.Column("status", sa.String(16), nullable=False, server_default="ready"),
    )
    op.alter_column("documents", "status", server_default="processing")
    op.add_column("documents", sa.Column("error_message", sa.Text(), nullable=True))
    op.create_check_constraint(
        "ck_documents_status", "documents", "status IN ('processing', 'ready', 'error')"
    )


def downgrade() -> None:
    op.drop_constraint("ck_documents_status", "documents", type_="check")
    op.drop_column("documents", "error_message")
    op.drop_column("documents", "status")
