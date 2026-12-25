"""order idempotency key and feature point-in-time indexes

Revision ID: 8b7c4e91f3a2
Revises: 2d02efe70f42
Create Date: 2026-12-24 07:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "8b7c4e91f3a2"
down_revision: str | Sequence[str] | None = "2d02efe70f42"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FEATURE_TABLES = ("alpha_factors", "sentiment_cache", "obi_metrics")


def upgrade() -> None:
    """Add idempotency_key to order_commands and PIT lookup indexes on feature tables."""
    op.add_column(
        "order_commands",
        sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        schema="platform",
    )
    op.create_unique_constraint(
        "order_commands_idempotency_key_key",
        "order_commands",
        ["idempotency_key"],
        schema="platform",
    )
    for table in FEATURE_TABLES:
        op.create_index(
            f"{table}_pit_idx",
            table,
            [
                "feature",
                "version",
                "symbol",
                sa.text("knowledge_ts DESC"),
                sa.text("time DESC"),
            ],
            unique=False,
            schema="platform",
        )


def downgrade() -> None:
    """Remove PIT lookup indexes and idempotency_key column."""
    for table in reversed(FEATURE_TABLES):
        op.drop_index(f"{table}_pit_idx", table_name=table, schema="platform")
    op.drop_constraint(
        "order_commands_idempotency_key_key",
        "order_commands",
        schema="platform",
        type_="unique",
    )
    op.drop_column("order_commands", "idempotency_key", schema="platform")
