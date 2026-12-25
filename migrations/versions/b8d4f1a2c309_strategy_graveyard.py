"""add platform.strategy_graveyard table

Revision ID: b8d4f1a2c309
Revises: a7c2e9f4b108
Create Date: 2026-12-25 06:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

# revision identifiers, used by Alembic.
revision: str = "b8d4f1a2c309"
down_revision: str | Sequence[str] | None = "a7c2e9f4b108"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create platform.strategy_graveyard preserving failed/retired research hypotheses."""
    op.create_table(
        "strategy_graveyard",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("strategy_name", sa.String(64), nullable=False),
        sa.Column("spec_hash", sa.String(64), nullable=False),
        sa.Column("hypothesis", sa.Text, nullable=False),
        sa.Column("spec", JSONB, nullable=False),
        sa.Column("metrics", JSONB, nullable=False),
        sa.Column("failure_reasons", JSONB, nullable=False),
        sa.Column("regime_context", sa.String(32), nullable=False, server_default="unknown"),
        sa.Column("retired_from", sa.String(16), nullable=False, server_default="research"),
        schema="platform",
    )
    op.create_index(
        "strategy_graveyard_name_idx",
        "strategy_graveyard",
        ["strategy_name"],
        schema="platform",
    )
    op.create_index(
        "strategy_graveyard_hash_idx",
        "strategy_graveyard",
        ["spec_hash"],
        schema="platform",
    )


def downgrade() -> None:
    """Drop platform.strategy_graveyard."""
    op.drop_index("strategy_graveyard_hash_idx", table_name="strategy_graveyard", schema="platform")
    op.drop_index("strategy_graveyard_name_idx", table_name="strategy_graveyard", schema="platform")
    op.drop_table("strategy_graveyard", schema="platform")
