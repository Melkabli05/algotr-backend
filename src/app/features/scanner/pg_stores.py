"""PostgreSQL stores replacing local `filings.sqlite` and `news.sqlite`."""

from collections import defaultdict
from collections.abc import Collection, Iterable, Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine

from app.core.tables import (
    article_sentiment,
    news_article_symbols,
    news_articles,
    news_sentiment_cache,
    news_tracked,
    sec_filings,
    sec_filings_checked,
    sentiment_gate,
)
from app.features.scanner import headlines as headline_rules
from app.features.scanner.filings import Filing
from app.features.scanner.headlines import Event
from app.features.scanner.news import SUMMARY_CHARS, Headline, Sentiment, parse
from app.features.scanner.sentiment import MIN_GATE_SAMPLE, MODEL, OPEN_RATE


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


class PostgresNewsRepository:
    """Drop-in PostgreSQL replacement for SQLite `NewsStore` implementing `NewsRepository`."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def add(self, articles: Iterable[dict[str, Any]]) -> int:
        items = list(articles)
        if not items:
            return 0
        ids = [int(item["id"]) for item in items]
        with self.engine.begin() as connection:
            known = int(
                connection.execute(
                    sa.select(sa.func.count())
                    .select_from(news_articles)
                    .where(news_articles.c.id.in_(ids))
                ).scalar_one()
            )
            for item in items:
                tags = sorted({str(symbol).upper() for symbol in item["symbols"]})
                event = headline_rules.classify(str(item["headline"]), len(tags))
                raw_created = item["created_at"]
                created = (
                    raw_created if isinstance(raw_created, datetime) else parse(str(raw_created))
                )
                stmt = insert(news_articles).values(
                    id=int(item["id"]),
                    created=created,
                    source=str(item["source"]),
                    headline=str(item["headline"]),
                    summary=(str(item.get("summary") or ""))[:SUMMARY_CHARS],
                    url=item.get("url"),
                    tags=len(tags),
                    kind=event.kind,
                    direction=event.direction,
                    severity=event.severity,
                    label=event.label,
                )
                connection.execute(
                    stmt.on_conflict_do_update(
                        index_elements=[news_articles.c.id],
                        set_={
                            "headline": stmt.excluded.headline,
                            "summary": stmt.excluded.summary,
                            "url": stmt.excluded.url,
                            "tags": stmt.excluded.tags,
                            "kind": stmt.excluded.kind,
                            "direction": stmt.excluded.direction,
                            "severity": stmt.excluded.severity,
                            "label": stmt.excluded.label,
                        },
                    )
                )
                if tags:
                    tag_stmt = insert(news_article_symbols).values(
                        [{"article_id": int(item["id"]), "symbol": s} for s in tags]
                    )
                    connection.execute(tag_stmt.on_conflict_do_nothing())
        return max(0, len(items) - known)

    def retype(self) -> None:
        with self.engine.begin() as connection:
            rows = connection.execute(
                sa.select(news_articles.c.id, news_articles.c.headline, news_articles.c.tags)
            ).all()
            for row in rows:
                event = headline_rules.classify(str(row.headline), int(row.tags))
                connection.execute(
                    sa.update(news_articles)
                    .where(news_articles.c.id == row.id)
                    .values(
                        kind=event.kind,
                        direction=event.direction,
                        severity=event.severity,
                        label=event.label,
                    )
                )

    def latest(self) -> datetime | None:
        with self.engine.connect() as connection:
            value: object = connection.execute(
                sa.select(sa.func.max(news_articles.c.created))
            ).scalar_one()
        return value if isinstance(value, datetime) else None

    def untracked(self, symbols: Sequence[str]) -> list[str]:
        if not symbols:
            return []
        with self.engine.connect() as connection:
            rows = connection.execute(sa.select(news_tracked.c.symbol)).all()
            have = {str(row[0]) for row in rows}
        return [symbol for symbol in symbols if symbol not in have]

    def track(self, symbols: Iterable[str], now: datetime) -> None:
        rows = [{"symbol": str(symbol), "since": now} for symbol in symbols]
        if not rows:
            return
        with self.engine.begin() as connection:
            stmt = insert(news_tracked).values(rows).on_conflict_do_nothing()
            connection.execute(stmt)

    def of(self, symbols: Sequence[str], since: datetime) -> dict[str, list[Headline]]:
        found: dict[str, list[Headline]] = defaultdict(list)
        names = [str(symbol).upper() for symbol in symbols]
        if not names:
            return found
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
                .where(news_article_symbols.c.symbol.in_(names), news_articles.c.created >= since)
                .order_by(news_articles.c.created.desc())
            ).mappings()
            for row in rows:
                found[str(row["symbol"])].append(
                    Headline(
                        id=int(row["id"]),
                        time=row["created"],
                        source=str(row["source"]),
                        headline=str(row["headline"]),
                        url=row["url"],
                        tags=int(row["tags"]),
                        event=Event(
                            kind=row["kind"],
                            direction=row["direction"],
                            severity=row["severity"],
                            label=str(row["label"]),
                        ),
                    )
                )
        return found

    def count(self) -> int:
        with self.engine.connect() as connection:
            return int(
                connection.execute(
                    sa.select(sa.func.count()).select_from(news_articles)
                ).scalar_one()
            )

    def high_severity(self, members: Collection[str]) -> list[dict[str, Any]]:
        names = sorted({str(symbol).upper() for symbol in members})
        if not names:
            return []
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(
                    news_article_symbols.c.symbol,
                    news_articles.c.created,
                    news_articles.c.tags,
                    news_articles.c.kind,
                    news_articles.c.direction,
                    news_articles.c.severity,
                    news_articles.c.label,
                )
                .join(news_articles, news_articles.c.id == news_article_symbols.c.article_id)
                .where(
                    news_articles.c.severity == "high",
                    news_article_symbols.c.symbol.in_(names),
                )
            ).mappings()
            return [dict(row) for row in rows]

    def scored_headlines(
        self, model: str, symbols: Sequence[str], start: datetime, end: datetime
    ) -> list[dict[str, Any]]:
        names = [str(symbol).upper() for symbol in symbols]
        if not names:
            return []
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(
                    news_articles.c.id,
                    news_articles.c.created,
                    news_sentiment_cache.c.score,
                    news_sentiment_cache.c.risk,
                    news_sentiment_cache.c.uncertainty,
                )
                .distinct()
                .select_from(
                    news_article_symbols.join(
                        news_articles, news_articles.c.id == news_article_symbols.c.article_id
                    )
                    .join(article_sentiment, article_sentiment.c.article_id == news_articles.c.id)
                    .join(
                        news_sentiment_cache,
                        sa.and_(
                            news_sentiment_cache.c.text_hash == article_sentiment.c.text_hash,
                            news_sentiment_cache.c.model == model,
                        ),
                    )
                )
                .where(
                    news_article_symbols.c.symbol.in_(names),
                    news_articles.c.created >= start,
                    news_articles.c.created < end,
                )
            ).mappings()
            return [dict(row) for row in rows]

    def sentiment_gate_tau(self, model: str) -> float | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                sa.select(sentiment_gate.c.tau).where(sentiment_gate.c.model == model)
            ).one_or_none()
        return None if row is None else float(row[0])


class PostgresSentimentStore:
    """Drop-in PostgreSQL replacement for SQLite `SentimentStore`."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    def unscored(self, limit: int) -> list[tuple[int, str]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(news_articles.c.id, news_articles.c.headline)
                .select_from(
                    news_articles.outerjoin(
                        article_sentiment, article_sentiment.c.article_id == news_articles.c.id
                    )
                )
                .where(
                    article_sentiment.c.article_id.is_(None),
                    sa.func.trim(news_articles.c.headline) != "",
                )
                .order_by(news_articles.c.created.desc())
                .limit(limit)
            ).all()
            return [(int(row[0]), str(row[1])) for row in rows]

    def cached(self, hashes: Collection[str], model: str) -> dict[str, Sentiment]:
        keys = sorted(set(hashes))
        if not keys:
            return {}
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(news_sentiment_cache).where(
                    news_sentiment_cache.c.model == model,
                    news_sentiment_cache.c.text_hash.in_(keys),
                )
            ).mappings()
            return {
                str(row["text_hash"]): Sentiment(
                    text_hash=str(row["text_hash"]),
                    model=str(row["model"]),
                    score=float(row["score"]),
                    risk=int(row["risk"]),
                    confidence=float(row["confidence"]),
                    positive=float(row["positive"]),
                    negative=float(row["negative"]),
                    neutral=float(row["neutral"]),
                    fallback=bool(row["fallback"]),
                    processed=row["processed"],
                    uncertainty=row["uncertainty"],
                )
                for row in rows
            }

    def add(self, records: list[Sentiment]) -> None:
        if not records:
            return
        rows = [
            {
                "text_hash": item.text_hash,
                "model": item.model,
                "score": item.score,
                "risk": item.risk,
                "confidence": item.confidence,
                "positive": item.positive,
                "negative": item.negative,
                "neutral": item.neutral,
                "fallback": bool(item.fallback),
                "processed": item.processed,
                "uncertainty": item.uncertainty,
            }
            for item in records
        ]
        with self.engine.begin() as connection:
            stmt = insert(news_sentiment_cache).values(rows).on_conflict_do_nothing()
            connection.execute(stmt)

    def unmeasured(self, limit: int, model: str = MODEL) -> list[tuple[str, str]]:
        with self.engine.connect() as connection:
            rows = connection.execute(
                sa.select(news_sentiment_cache.c.text_hash, news_articles.c.headline)
                .distinct()
                .select_from(
                    news_sentiment_cache.join(
                        article_sentiment,
                        article_sentiment.c.text_hash == news_sentiment_cache.c.text_hash,
                    ).join(news_articles, news_articles.c.id == article_sentiment.c.article_id)
                )
                .where(
                    news_sentiment_cache.c.model == model,
                    news_sentiment_cache.c.uncertainty.is_(None),
                )
                .limit(limit)
            ).all()
            return [(str(row[0]), str(row[1])) for row in rows]

    def measured(self, spreads: dict[str, float], model: str = MODEL) -> None:
        if not spreads:
            return
        with self.engine.begin() as connection:
            for key, value in spreads.items():
                connection.execute(
                    sa.update(news_sentiment_cache)
                    .where(
                        news_sentiment_cache.c.text_hash == key,
                        news_sentiment_cache.c.model == model,
                    )
                    .values(uncertainty=float(value))
                )

    def calibrate(self, now: datetime, model: str = MODEL) -> float | None:
        with self.engine.begin() as connection:
            rows = connection.execute(
                sa.select(news_sentiment_cache.c.uncertainty).where(
                    news_sentiment_cache.c.model == model,
                    news_sentiment_cache.c.uncertainty.is_not(None),
                    news_sentiment_cache.c.processed <= now,
                )
            ).all()
            values = [float(row[0]) for row in rows]
            if len(values) < MIN_GATE_SAMPLE:
                return None
            tau = float(np.quantile(values, OPEN_RATE))
            stmt = insert(sentiment_gate).values(
                model=model,
                tau=tau,
                open_rate=OPEN_RATE,
                sample_size=len(values),
                updated=now,
            )
            connection.execute(
                stmt.on_conflict_do_update(
                    index_elements=[sentiment_gate.c.model],
                    set_={
                        "tau": tau,
                        "open_rate": OPEN_RATE,
                        "sample_size": len(values),
                        "updated": now,
                    },
                )
            )
        return tau

    def gate(self, model: str = MODEL) -> float | None:
        with self.engine.connect() as connection:
            row = connection.execute(
                sa.select(sentiment_gate.c.tau).where(sentiment_gate.c.model == model)
            ).one_or_none()
        return None if row is None else float(row[0])

    def link(self, links: dict[int, str]) -> None:
        if not links:
            return
        rows = [{"article_id": int(aid), "text_hash": th} for aid, th in links.items()]
        with self.engine.begin() as connection:
            for item in rows:
                stmt = insert(article_sentiment).values(**item)
                connection.execute(
                    stmt.on_conflict_do_update(
                        index_elements=[article_sentiment.c.article_id],
                        set_={"text_hash": stmt.excluded.text_hash},
                    )
                )

    def counts(self, model: str) -> tuple[int, int, float | None, datetime | None]:
        with self.engine.connect() as connection:
            scored, below, last = connection.execute(
                sa.select(
                    sa.func.count(),
                    sa.func.avg(sa.case((news_sentiment_cache.c.fallback, 1.0), else_=0.0)),
                    sa.func.max(news_sentiment_cache.c.processed),
                ).where(news_sentiment_cache.c.model == model)
            ).one()
            backlog = connection.execute(
                sa.select(sa.func.count())
                .select_from(
                    news_articles.outerjoin(
                        article_sentiment, article_sentiment.c.article_id == news_articles.c.id
                    )
                )
                .where(
                    article_sentiment.c.article_id.is_(None),
                    sa.func.trim(news_articles.c.headline) != "",
                )
            ).scalar_one()
        return (
            int(scored),
            int(backlog),
            None if below is None else float(below),
            last if isinstance(last, datetime) else None,
        )
