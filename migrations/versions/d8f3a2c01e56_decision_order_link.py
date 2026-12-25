"""Link explicitly reviewed advisory decisions to order commands."""

import sqlalchemy as sa
from alembic import op

revision = "d8f3a2c01e56"
down_revision = "c7f2e1b90d45"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("order_commands", sa.Column("decision_id", sa.Uuid()), schema="platform")
    op.create_index(
        "ix_platform_order_commands_decision_id",
        "order_commands",
        ["decision_id"],
        schema="platform",
    )
    op.create_foreign_key(
        "fk_order_command_decision",
        "order_commands",
        "decisions",
        ["decision_id"],
        ["id"],
        source_schema="platform",
        referent_schema="platform",
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_order_command_decision", "order_commands", schema="platform", type_="foreignkey"
    )
    op.drop_index(
        "ix_platform_order_commands_decision_id", table_name="order_commands", schema="platform"
    )
    op.drop_column("order_commands", "decision_id", schema="platform")
