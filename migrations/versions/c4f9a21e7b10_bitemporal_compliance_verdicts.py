"""bi-temporal compliance_verdicts ledger

Revision ID: c4f9a21e7b10
Revises: 8b7c4e91f3a2
Create Date: 2026-12-25 04:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c4f9a21e7b10"
down_revision: str | Sequence[str] | None = "8b7c4e91f3a2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COMPLIANCE_STATUSES = (
    "compliant",
    "watch",
    "breached_freeze_buys",
    "liquidation_window",
    "exited",
)


def upgrade() -> None:
    """Create append-only bi-temporal Shariah compliance verdicts table."""
    op.create_table(
        "compliance_verdicts",
        sa.Column("id", sa.BigInteger, primary_key=True, autoincrement=True),
        sa.Column("symbol", sa.String(32), nullable=False),
        sa.Column("standard", sa.String(32), nullable=False),
        sa.Column("as_of", sa.Date, nullable=False),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("allowed", sa.Boolean, nullable=False),
        sa.Column("business_passed", sa.Boolean, nullable=False),
        sa.Column("debt_ratio", sa.Float),
        sa.Column("cash_ratio", sa.Float),
        sa.Column("receivables_ratio", sa.Float),
        sa.Column("impure_income_ratio", sa.Float),
        sa.Column("min_headroom", sa.Float),
        sa.Column("source", sa.String(64), nullable=False),
        sa.Column("rationale", sa.Text, nullable=False),
        sa.CheckConstraint(f"status in {COMPLIANCE_STATUSES}", name="compliance_verdict_status"),
        schema="platform",
    )
    op.create_index(
        "compliance_verdicts_pit_idx",
        "compliance_verdicts",
        ["symbol", "standard", "as_of", "recorded_at"],
        schema="platform",
    )


def downgrade() -> None:
    """Drop bi-temporal Shariah compliance verdicts table."""
    op.drop_index(
        "compliance_verdicts_pit_idx",
        table_name="compliance_verdicts",
        schema="platform",
    )
    op.drop_table("compliance_verdicts", schema="platform")
