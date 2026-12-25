"""add platform.portfolios table for multi-portfolio isolation policies

Revision ID: c9e5a2b3d410
Revises: b8d4f1a2c309
Create Date: 2026-12-25 06:15:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB, UUID

# revision identifiers, used by Alembic.
revision: str = "c9e5a2b3d410"
down_revision: str | Sequence[str] | None = "b8d4f1a2c309"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create platform.portfolios storing isolated risk, reserve, and Shariah mandates."""
    op.create_table(
        "portfolios",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "created",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("name", sa.String(64), nullable=False, unique=True),
        sa.Column("shariah_standard", sa.String(32), nullable=False, server_default="AAOIFI_21"),
        sa.Column("capital_usd", sa.Float, nullable=False),
        sa.Column("max_gross", sa.Float, nullable=False, server_default="1.0"),
        sa.Column("max_drawdown", sa.Float, nullable=False, server_default="0.15"),
        sa.Column("max_single_name", sa.Float, nullable=False, server_default="0.15"),
        sa.Column("cash_reserve_ratio", sa.Float, nullable=False, server_default="0.10"),
        sa.Column("allowed_strategies", JSONB, nullable=False, server_default="[]"),
        sa.Column("active", sa.Boolean, nullable=False, server_default="true"),
        sa.CheckConstraint("max_gross > 0 and max_gross <= 1.0", name="portfolio_max_gross"),
        schema="platform",
    )


def downgrade() -> None:
    """Drop platform.portfolios."""
    op.drop_table("portfolios", schema="platform")
