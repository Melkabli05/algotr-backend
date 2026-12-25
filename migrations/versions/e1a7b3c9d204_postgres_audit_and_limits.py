"""add platform.audit_events and platform.risk_limits

Revision ID: e1a7b3c9d204
Revises: c4f9a21e7b10
Create Date: 2026-12-25 04:55:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

# revision identifiers, used by Alembic.
revision: str = "e1a7b3c9d204"
down_revision: str | Sequence[str] | None = "c4f9a21e7b10"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create Postgres hash-chained audit_events and singleton risk_limits tables."""
    op.create_table(
        "audit_events",
        sa.Column("seq", sa.BigInteger, primary_key=True),
        sa.Column("time", sa.String(64), nullable=False),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("payload", JSONB, nullable=False),
        sa.Column("previous", sa.String(64), nullable=False),
        sa.Column("hash", sa.String(64), nullable=False),
        schema="platform",
    )
    op.create_index(
        "audit_events_kind_idx",
        "audit_events",
        ["kind"],
        schema="platform",
    )
    op.create_table(
        "risk_limits",
        sa.Column("id", sa.SmallInteger, primary_key=True, server_default="1"),
        sa.Column("limits", JSONB, nullable=False),
        sa.Column(
            "updated",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.CheckConstraint("id = 1", name="one_risk_limits"),
        schema="platform",
    )


def downgrade() -> None:
    """Drop platform.risk_limits and platform.audit_events."""
    op.drop_table("risk_limits", schema="platform")
    op.drop_index("audit_events_kind_idx", table_name="audit_events", schema="platform")
    op.drop_table("audit_events", schema="platform")
