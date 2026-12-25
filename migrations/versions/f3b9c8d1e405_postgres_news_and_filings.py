"""add platform.sec_filings, news_articles, and news_article_symbols

Revision ID: f3b9c8d1e405
Revises: e1a7b3c9d204
Create Date: 2026-12-25 05:05:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

# revision identifiers, used by Alembic.
revision: str = "f3b9c8d1e405"
down_revision: str | Sequence[str] | None = "e1a7b3c9d204"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create Postgres tables replacing local filings.sqlite and news.sqlite."""
    op.create_table(
        "sec_filings",
        sa.Column("accession", sa.String(64), primary_key=True),
        sa.Column("symbol", sa.String(32), nullable=False),
        sa.Column("form", sa.String(16), nullable=False),
        sa.Column("items", JSONB, nullable=False),
        sa.Column("filed", sa.Date, nullable=False),
        schema="platform",
    )
    op.create_index(
        "sec_filings_symbol_filed_idx",
        "sec_filings",
        ["symbol", "filed"],
        schema="platform",
    )
    op.create_table(
        "news_articles",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("created", sa.DateTime(timezone=True), nullable=False),
        sa.Column("source", sa.String(64), nullable=False),
        sa.Column("headline", sa.Text, nullable=False),
        sa.Column("summary", sa.Text),
        sa.Column("url", sa.Text),
        sa.Column("tags", sa.Integer, nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("direction", sa.String(16), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("label", sa.String(128), nullable=False),
        schema="platform",
    )
    op.create_table(
        "news_article_symbols",
        sa.Column(
            "article_id",
            sa.BigInteger,
            sa.ForeignKey("platform.news_articles.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("symbol", sa.String(32), primary_key=True),
        schema="platform",
    )
    op.create_index(
        "news_article_symbols_symbol_idx",
        "news_article_symbols",
        ["symbol", "article_id"],
        schema="platform",
    )


def downgrade() -> None:
    """Drop Postgres news and SEC filings tables."""
    op.drop_index(
        "news_article_symbols_symbol_idx",
        table_name="news_article_symbols",
        schema="platform",
    )
    op.drop_table("news_article_symbols", schema="platform")
    op.drop_table("news_articles", schema="platform")
    op.drop_index(
        "sec_filings_symbol_filed_idx",
        table_name="sec_filings",
        schema="platform",
    )
    op.drop_table("sec_filings", schema="platform")
