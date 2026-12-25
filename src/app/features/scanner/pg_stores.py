"""PostgreSQL stores replacing local `filings.sqlite` and `news.sqlite`."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine

from app.core.tables import news_article_symbols, news_articles, sec_filings, sec_filings_checked
from app.features.scanner.filings import Filing
from app.features.scanner.headlines import Event


class PostgresFilingStore:
    """SEC 8-K filings persisted in `platform.sec_filings`."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def add(self, filings: Iterable[Filing]) -> int:
        rows = [
            {
                "accession": item.accession,
                "symbol": item.symbol.upper(),
                "form": item.form,
                "items": list(item.items),
                "filed": item.filed,
            }
            for item in filings
        ]
        if not rows:
            return 0
        with self.engine.begin() as connection:
            statement = (
                insert(sec_filings)
                .values(rows)
                .on_conflict_do_nothing(index_elements=[sec_filings.c.accession])
                .returning(sec_filings.c.accession)
            )
            return len(connection.execute(statement).all())

    def for_symbols(self, symbols: Sequence[str], since: date) -> list[Filing]:
        names = [symbol.upper() for symbol in symbols]
        if not names:
            return []
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(sec_filings)
                .where(sec_filings.c.symbol.in_(names), sec_filings.c.filed >= since)
                .order_by(sec_filings.c.filed.desc())
            ).mappings()
            return [
                Filing(
                    symbol=str(row["symbol"]),
                    accession=str(row["accession"]),
                    form=str(row["form"]),
                    items=list(row["items"]),
                    filed=row["filed"],
                )
                for row in rows
            ]


class PostgresNewsStore:
    """News headlines and symbol tags persisted in `platform.news_articles`."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def add(
        self,
        articles: Iterable[
            tuple[int, datetime, str, str, str | None, str | None, list[str], Event]
        ],
    ) -> int:
        article_rows: list[dict[str, Any]] = []
        tag_rows: list[dict[str, Any]] = []
        for article_id, created, source, headline, summary, url, symbols, event in articles:
            upper_symbols = sorted({symbol.upper() for symbol in symbols})
            article_rows.append(
                {
                    "id": article_id,
                    "created": created,
                    "source": source,
                    "headline": headline,
                    "summary": summary,
                    "url": url,
                    "tags": len(upper_symbols),
                    "kind": event.kind,
                    "direction": event.direction,
                    "severity": event.severity,
                    "label": event.label,
                }
            )
            for symbol in upper_symbols:
                tag_rows.append({"article_id": article_id, "symbol": symbol})
        if not article_rows:
            return 0
        with self.engine.begin() as connection:
            inserted = connection.execute(
                insert(news_articles)
                .values(article_rows)
                .on_conflict_do_nothing(index_elements=[news_articles.c.id])
                .returning(news_articles.c.id)
            ).all()
            if tag_rows:
                connection.execute(
                    insert(news_article_symbols)
                    .values(tag_rows)
                    .on_conflict_do_nothing(
                        index_elements=[
                            news_article_symbols.c.article_id,
                            news_article_symbols.c.symbol,
                        ]
                    )
                )
            return len(inserted)

    def for_symbols(self, symbols: Sequence[str], since: datetime) -> list[dict[str, Any]]:
        names = [symbol.upper() for symbol in symbols]
        if not names:
            return []
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(
                    news_article_symbols.c.symbol,
                    news_articles.c.id,
                    news_articles.c.created,
                    news_articles.c.source,
                    news_articles.c.headline,
                    news_articles.c.url,
                    news_articles.c.tags,
                    news_articles.c.kind,
                    news_articles.c.direction,
                    news_articles.c.severity,
                    news_articles.c.label,
                )
                .join(news_articles, news_articles.c.id == news_article_symbols.c.article_id)
                .where(
                    news_article_symbols.c.symbol.in_(names),
                    news_articles.c.created >= since,
                )
                .order_by(news_articles.c.created.desc())
            ).mappings()
            return [dict(row) for row in rows]


class PostgresEdgarStore:
    """Drop-in PostgreSQL replacement for SQLite `FilingStore` implementing `FilingRepository`."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def add(self, symbol: str, filings: Iterable[Filing], now: datetime) -> None:
        ticker = symbol.upper()
        rows = [
            {
                "accession": item.accession,
                "symbol": item.symbol.upper(),
                "form": item.form,
                "items": list(item.items),
                "filed": item.filed,
            }
            for item in filings
        ]
        with self.engine.begin() as connection:
            if rows:
                statement = insert(sec_filings).values(rows)
                connection.execute(
                    statement.on_conflict_do_update(
                        index_elements=[sec_filings.c.accession],
                        set_={
                            "symbol": statement.excluded.symbol,
                            "form": statement.excluded.form,
                            "items": statement.excluded["items"],
                            "filed": statement.excluded.filed,
                        },
                    )
                )
            checked_stmt = insert(sec_filings_checked).values(symbol=ticker, checked_at=now)
            connection.execute(
                checked_stmt.on_conflict_do_update(
                    index_elements=[sec_filings_checked.c.symbol],
                    set_={"checked_at": now},
                )
            )

    def checked(self) -> dict[str, datetime]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(sec_filings_checked.c.symbol, sec_filings_checked.c.checked_at)
            ).all()
            return {str(row[0]): row[1] for row in rows}

    def of(self, symbols: Sequence[str], since: date) -> dict[str, list[Filing]]:
        found: dict[str, list[Filing]] = defaultdict(list)
        names = [symbol.upper() for symbol in symbols]
        if not names:
            return found
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(sec_filings)
                .where(sec_filings.c.symbol.in_(names), sec_filings.c.filed >= since)
                .order_by(sec_filings.c.filed.desc())
            ).mappings()
            for row in rows:
                sym = str(row["symbol"])
                found[sym].append(
                    Filing(
                        symbol=sym,
                        accession=str(row["accession"]),
                        form=str(row["form"]),
                        items=list(row["items"]),
                        filed=row["filed"],
                    )
                )
        return found
