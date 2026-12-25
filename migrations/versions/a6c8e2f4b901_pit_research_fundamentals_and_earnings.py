"""persist point-in-time quality fundamentals and earnings events

Revision ID: a6c8e2f4b901
Revises: f3b9c8d1e405
Create Date: 2026-12-25 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "a6c8e2f4b901"
down_revision: str | Sequence[str] | None = ("f3b9c8d1e405", "e1a7c4d5f632")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "research_data",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("symbol", sa.String(32), nullable=False),
        sa.Column("dataset", sa.String(32), nullable=False),
        sa.Column("observation_date", sa.Date, nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("source_key", sa.String(128), nullable=False),
        sa.Column("payload", JSONB, nullable=False),
        sa.Column(
            "recorded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.UniqueConstraint(
            "symbol", "dataset", "source", "source_key", name="research_data_source_key"
        ),
        schema="platform",
    )
    op.create_index(
        "research_data_pit_idx",
        "research_data",
        ["dataset", "symbol", "available_at"],
        schema="platform",
    )


def downgrade() -> None:
    op.drop_index("research_data_pit_idx", table_name="research_data", schema="platform")
    op.drop_table("research_data", schema="platform")
