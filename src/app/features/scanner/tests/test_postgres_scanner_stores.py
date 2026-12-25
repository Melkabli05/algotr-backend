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


def test_postgres_news_and_sentiment_full_pipeline(database: sa.engine.Engine) -> None:
    import pandas as pd

    from app.features.scanner import mood, vetoes
    from app.features.scanner.news import NewsRepository, Sentiment
    from app.features.scanner.pg_stores import PostgresNewsRepository, PostgresSentimentStore
    from app.features.scanner.sentiment import MODEL, Scorer, SentimentRepository

    news_repo: NewsRepository = PostgresNewsRepository(database)
    sent_repo: SentimentRepository = PostgresSentimentStore(database)
    now = datetime(2026, 7, 1, 14, 0, tzinfo=UTC)

    # Track & ingest two articles (one high-severity halt for veto onset).
    assert news_repo.untracked(["AAPL", "MSFT"]) == ["AAPL", "MSFT"]
    news_repo.track(["AAPL"], now)
    assert news_repo.untracked(["AAPL", "MSFT"]) == ["MSFT"]

    added = news_repo.add(
        [
            {
                "id": 501,
                "created_at": now.isoformat(),
                "source": "Reuters",
                "headline": "AAPL faces trading halt investigation",
                "summary": "Brief",
                "url": "https://example.com/501",
                "symbols": ["AAPL"],
            },
            {
                "id": 502,
                "created_at": now.isoformat(),
                "source": "Reuters",
                "headline": "MSFT beats earnings expectations strongly",
                "summary": "Strong quarter",
                "url": "https://example.com/502",
                "symbols": ["MSFT"],
            },
        ]
    )
    assert added == 2
    assert news_repo.count() == 2
    assert news_repo.latest() == now

    # Unscored -> add sentiment -> link -> counts -> measured.
    unscored = sent_repo.unscored(10)
    assert len(unscored) == 2
    sent_repo.add(
        [
            Sentiment(
                text_hash="h1",
                model=MODEL,
                score=-0.8,
                risk=1,
                confidence=0.95,
                positive=0.02,
                negative=0.93,
                neutral=0.05,
                fallback=False,
                processed=now,
                uncertainty=None,
            ),
            Sentiment(
                text_hash="h2",
                model=MODEL,
                score=0.7,
                risk=0,
                confidence=0.91,
                positive=0.88,
                negative=0.03,
                neutral=0.09,
                fallback=False,
                processed=now,
                uncertainty=0.05,
            ),
        ]
    )
    sent_repo.link({501: "h1", 502: "h2"})
    assert sent_repo.unmeasured(10, MODEL) == [("h1", "AAPL faces trading halt investigation")]
    sent_repo.measured({"h1": 0.04}, MODEL)
    scored_n, backlog_n, fallback_rate, last_ts = sent_repo.counts(MODEL)
    assert scored_n == 2 and backlog_n == 0 and fallback_rate == 0.0 and last_ts == now

    # Scorer works seamlessly with PostgresSentimentStore.
    scorer = Scorer(news_repo, store=sent_repo)
    assert scorer.store is sent_repo

    # mood.scored & vetoes.onsets both work on PostgresNewsRepository with zero SQLite.
    frame = mood.scored(
        news_repo,
        ["AAPL", "MSFT"],
        start=datetime(2026, 6, 30, 0, 0, tzinfo=UTC),
        end=datetime(2026, 7, 2, 0, 0, tzinfo=UTC),
    )
    assert len(frame) == 2

    sessions = pd.bdate_range("2026-06-29", periods=5)
    onset_df = vetoes.onsets(news_repo, ["AAPL", "MSFT"], sessions)
    assert isinstance(onset_df, pd.DataFrame)
