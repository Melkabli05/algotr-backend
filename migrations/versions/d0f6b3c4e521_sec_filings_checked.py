"""add platform.sec_filings_checked table

Revision ID: d0f6b3c4e521
Revises: c9e5a2b3d410
Create Date: 2026-12-25 06:25:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d0f6b3c4e521"
down_revision: str | Sequence[str] | None = "c9e5a2b3d410"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create platform.sec_filings_checked tracking last SEC EDGAR poll time per symbol."""
    op.create_table(
        "sec_filings_checked",
        sa.Column("symbol", sa.String(32), primary_key=True),
        sa.Column("checked_at", sa.DateTime(timezone=True), nullable=False),
        schema="platform",
    )


def downgrade() -> None:
    """Drop platform.sec_filings_checked."""
    op.drop_table("sec_filings_checked", schema="platform")
