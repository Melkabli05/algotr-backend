"""add platform.news_tracked, news_sentiment_cache, article_sentiment, and sentiment_gate tables

Revision ID: e1a7c4d5f632
Revises: d0f6b3c4e521
Create Date: 2026-12-25 06:35:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e1a7c4d5f632"
down_revision: str | Sequence[str] | None = "d0f6b3c4e521"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create Postgres tables replacing remaining SQLite tables in news.sqlite."""
    op.create_table(
        "news_tracked",
        sa.Column("symbol", sa.String(32), primary_key=True),
        sa.Column("since", sa.DateTime(timezone=True), nullable=False),
        schema="platform",
    )
    op.create_table(
        "news_sentiment_cache",
        sa.Column("text_hash", sa.String(64), primary_key=True),
        sa.Column("model", sa.String(128), primary_key=True),
        sa.Column("score", sa.Float, nullable=False),
        sa.Column("risk", sa.Integer, nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("positive", sa.Float, nullable=False),
        sa.Column("negative", sa.Float, nullable=False),
        sa.Column("neutral", sa.Float, nullable=False),
        sa.Column("fallback", sa.Boolean, nullable=False),
        sa.Column("processed", sa.DateTime(timezone=True), nullable=False),
        sa.Column("uncertainty", sa.Float),
        schema="platform",
    )
    op.create_table(
        "article_sentiment",
        sa.Column(
            "article_id",
            sa.BigInteger,
            sa.ForeignKey("platform.news_articles.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("text_hash", sa.String(64), nullable=False),
        schema="platform",
    )
    op.create_table(
        "sentiment_gate",
        sa.Column("model", sa.String(128), primary_key=True),
        sa.Column("tau", sa.Float, nullable=False),
        sa.Column("open_rate", sa.Float, nullable=False),
        sa.Column("sample_size", sa.Integer, nullable=False),
        sa.Column("updated", sa.DateTime(timezone=True), nullable=False),
        schema="platform",
    )


def downgrade() -> None:
    """Drop Postgres news tracking and sentiment tables."""
    op.drop_table("sentiment_gate", schema="platform")
    op.drop_table("article_sentiment", schema="platform")
    op.drop_table("news_sentiment_cache", schema="platform")
    op.drop_table("news_tracked", schema="platform")
