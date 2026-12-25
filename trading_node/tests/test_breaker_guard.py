from datetime import UTC, datetime, timedelta

import sqlalchemy as sa

from app.core import breakers
from trading_node.actors.breaker_guard import GuardThresholds, NodeBreakerGuard


def test_node_breaker_guard_trips_system_and_portfolio_breakers(
    database: sa.engine.Engine,
) -> None:
    guard = NodeBreakerGuard(
        database,
        GuardThresholds(daily_loss_limit=0.03, max_drawdown=0.10),
    )
    day1 = datetime(2026, 6, 1, 14, 30, tzinfo=UTC)
    assert guard.evaluate(100_000.0, day1) == []
    assert guard.evaluate(98_000.0, day1 + timedelta(hours=1)) == []

    # 3.5% intraday drop trips the system breaker.
    tripped = guard.evaluate(96_500.0, day1 + timedelta(hours=2))
    assert len(tripped) == 1
    with database.connect() as connection:
        assert breakers.stopped(connection) is not None

    # Across later days, a 12% peak-to-trough drop trips the portfolio breaker.
    day2 = day1 + timedelta(days=1)
    assert guard.evaluate(96_500.0, day2) == []
    day3 = day2 + timedelta(days=1)
    assert guard.evaluate(95_000.0, day3) == []
    day4 = day3 + timedelta(days=1)
    tripped_dd = guard.evaluate(88_000.0, day4)
    assert len(tripped_dd) == 1
    assert "trailing drawdown" in tripped_dd[0]
    with database.connect() as connection:
        assert breakers.portfolio_cut(connection) is True


def test_factory_limit_store_respects_state_backend(database: sa.engine.Engine) -> None:
    from app.core.limits import LimitStore, PostgresLimitStore
    from app.core.settings import Settings
    from trading_node import factory

    local = Settings(alpaca_api_key="PK123", alpaca_api_secret="secret", state_backend="local")
    assert isinstance(factory.limit_store(local, database), LimitStore)

    pg = Settings(alpaca_api_key="PK123", alpaca_api_secret="secret", state_backend="postgres")
    assert isinstance(factory.limit_store(pg, database), PostgresLimitStore)
