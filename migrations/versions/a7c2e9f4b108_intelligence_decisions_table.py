"""add platform.decisions table for unified TradeDecision audit records

Revision ID: a7c2e9f4b108
Revises: f3b9c8d1e405
Create Date: 2026-12-25 05:15:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

# revision identifiers, used by Alembic.
revision: str = "a7c2e9f4b108"
down_revision: str | Sequence[str] | None = "f3b9c8d1e405"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

DECISION_ACTIONS = ("authorize", "do_nothing", "reject")


def upgrade() -> None:
    """Create platform.decisions for structured, explainable trade authorization logs."""
    op.create_table(
        "decisions",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "created",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("as_of", sa.Date, nullable=False),
        sa.Column("instrument", sa.String(32), nullable=False),
        sa.Column("strategy", sa.String(64), nullable=False),
        sa.Column("action", sa.String(16), nullable=False),
        sa.Column("authorized", sa.Boolean, nullable=False),
        sa.Column("proposed_weight", sa.Float, nullable=False),
        sa.Column("payload", JSONB, nullable=False),
        sa.CheckConstraint(f"action in {DECISION_ACTIONS}", name="decision_action"),
        schema="platform",
    )
    op.create_index(
        "ix_platform_decisions_instrument", "decisions", ["instrument"], schema="platform"
    )
    op.create_index("ix_platform_decisions_strategy", "decisions", ["strategy"], schema="platform")


def downgrade() -> None:
    """Drop platform.decisions."""
    op.drop_index("ix_platform_decisions_strategy", table_name="decisions", schema="platform")
    op.drop_index("ix_platform_decisions_instrument", table_name="decisions", schema="platform")
    op.drop_table("decisions", schema="platform")
