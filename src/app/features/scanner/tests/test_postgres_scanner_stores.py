from datetime import UTC, date, datetime

import sqlalchemy as sa

from app.features.scanner.filings import Filing
from app.features.scanner.headlines import Event
from app.features.scanner.pg_stores import PostgresFilingStore, PostgresNewsStore


def test_postgres_filing_store_deduplicates_and_filters(database: sa.engine.Engine) -> None:
    store = PostgresFilingStore(database)
    filings = [
        Filing(
            symbol="aapl",
            accession="0001-26-000001",
            form="8-K",
            items=["2.02"],
            filed=date(2026, 5, 1),
        ),
        Filing(
            symbol="MSFT",
            accession="0001-26-000002",
            form="8-K",
            items=["4.02"],
            filed=date(2026, 6, 15),
        ),
    ]
    assert store.add(filings) == 2
    assert store.add(filings) == 0

    recent = store.for_symbols(["AAPL", "MSFT"], since=date(2026, 6, 1))
    assert [row.symbol for row in recent] == ["MSFT"]


def test_postgres_news_store_deduplicates_and_queries_by_symbol(
    database: sa.engine.Engine,
) -> None:
    store = PostgresNewsStore(database)
    event = Event(kind="results", direction="positive", severity="medium", label="Earnings beat")
    t1 = datetime(2026, 6, 1, 14, 0, tzinfo=UTC)
    t2 = datetime(2026, 6, 10, 14, 0, tzinfo=UTC)
    articles = [
        (101, t1, "Reuters", "Old story", None, "https://example.com/1", ["AAPL"], event),
        (
            102,
            t2,
            "Reuters",
            "Joint story",
            "Summary",
            "https://example.com/2",
            ["aapl", "msft"],
            event,
        ),
    ]
    assert store.add(articles) == 2
    assert store.add(articles) == 0

    found = store.for_symbols(["MSFT"], since=datetime(2026, 6, 5, 0, 0, tzinfo=UTC))
    assert len(found) == 1
    assert found[0]["id"] == 102
    assert found[0]["tags"] == 2


def test_postgres_edgar_store_implements_filing_repository(database: sa.engine.Engine) -> None:
    from app.features.scanner.filings import Edgar, FilingRepository
    from app.features.scanner.pg_stores import PostgresEdgarStore

    store = PostgresEdgarStore(database)
    repo: FilingRepository = store
    now = datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
    repo.add(
        "aapl",
        [
            Filing(
                symbol="AAPL",
                accession="0001-26-900001",
                form="8-K",
                items=["2.02"],
                filed=date(2026, 6, 20),
            )
        ],
        now,
    )
    checked = repo.checked()
    assert checked["AAPL"] == now

    grouped = repo.of(["AAPL", "MSFT"], since=date(2026, 6, 1))
    assert len(grouped["AAPL"]) == 1
    assert grouped["AAPL"][0].accession == "0001-26-900001"
    assert grouped["MSFT"] == []

    # Verify Edgar accepts PostgresEdgarStore directly.
    import httpx

    edgar = Edgar("test@example.com", repo, http=httpx.Client())
    edgar.http.close()
    assert edgar.store is repo
