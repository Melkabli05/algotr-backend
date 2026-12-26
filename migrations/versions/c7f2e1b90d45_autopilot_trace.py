"""Persist exact autopilot target batch correlation."""

import sqlalchemy as sa
from alembic import op

revision = "c7f2e1b90d45"
down_revision = "a6c8e2f4b901"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("autopilot", sa.Column("target_batch_id", sa.Uuid()), schema="platform")
    op.add_column("arbiter_runs", sa.Column("target_batch_id", sa.Uuid()), schema="platform")
    op.create_index(
        "ix_platform_arbiter_runs_target_batch_id",
        "arbiter_runs",
        ["target_batch_id"],
        schema="platform",
    )


def downgrade() -> None:
    op.drop_index(
        "ix_platform_arbiter_runs_target_batch_id", table_name="arbiter_runs", schema="platform"
    )
    op.drop_column("arbiter_runs", "target_batch_id", schema="platform")
    op.drop_column("autopilot", "target_batch_id", schema="platform")
