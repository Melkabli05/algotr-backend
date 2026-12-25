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


def test_node_breaker_guard_checks_uncertainty_stale_feed_and_slippage(
    database: sa.engine.Engine,
) -> None:
    guard = NodeBreakerGuard(
        database,
        GuardThresholds(max_uncertainty=0.80, max_stale_seconds=60.0, max_slippage_bps=50.0),
    )
    ok, reason = guard.check_uncertainty(0.50)
    assert ok is True
    assert reason is None

    ok_high, reason_high = guard.check_uncertainty(0.85)
    assert ok_high is False
    assert reason_high is not None and "Uncertainty" in reason_high

    ok_nan, reason_nan = guard.check_uncertainty(float("nan"))
    assert ok_nan is False
    assert reason_nan is not None and "Non-finite" in reason_nan

    now = datetime(2026, 6, 1, 15, 0, tzinfo=UTC)
    assert guard.check_stale_feed(now - timedelta(seconds=30), now) == []
    stale = guard.check_stale_feed(now - timedelta(seconds=90), now)
    assert len(stale) == 1
    assert "stale" in stale[0]
    with database.connect() as connection:
        assert breakers.stopped(connection) is not None

    # Fresh database check for slippage guard (buy fill well above expected trips system breaker).
    assert guard.check_execution_slippage(100.0, 100.20, "buy", now) == []
    assert guard.check_execution_slippage(100.0, 101.00, "sell", now) == []  # favorable fill
    slip = guard.check_execution_slippage(100.0, 100.75, "buy", now)
    assert len(slip) == 1
    assert "slippage" in slip[0]
    slip_sell = guard.check_execution_slippage(100.0, 99.20, "sell", now)
    assert len(slip_sell) == 1
    assert "sell" in slip_sell[0]


def test_commands_verdict_prefers_bitemporal_verdicts_then_fallback(
    database: sa.engine.Engine,
) -> None:
    from datetime import date

    from app.core.tables import compliance, compliance_verdicts
    from trading_node import commands

    with database.begin() as conn:
        # 1. Fail-closed when missing from both tables.
        assert commands.verdict(conn, "MISSING") is None

        # 2. Fallback to legacy compliance table when no bi-temporal verdict exists.
        conn.execute(sa.insert(compliance).values(symbol="OLD", allowed=True, reason="Legacy pass"))
        assert commands.verdict(conn, "OLD") == (True, "Legacy pass")

        # 3. Bi-temporal verdict overrides legacy compliance row.
        conn.execute(
            sa.insert(compliance_verdicts).values(
                symbol="OLD",
                standard="AAOIFI_21",
                as_of=date(2026, 6, 30),
                status="breached_freeze_buys",
                allowed=False,
                business_passed=True,
                source="edgar",
                rationale="Debt ratio breached",
            )
        )
        assert commands.verdict(conn, "OLD") == (False, "Debt ratio breached")


def test_arbitrate_forwards_look_through_limits() -> None:
    from trading_node.arbiter import Limits, StrategyTarget, arbitrate

    targets = [
        StrategyTarget(
            strategy="s1",
            stage="live",
            allocation=1.0,
            weights={"SPUS": 0.60, "AAPL": 0.20},
        )
    ]
    res = arbitrate(
        targets,
        Limits(sector_share=1.0, correlation=0.99, gross=1.0, net=1.0),
        lambda s: "Fund" if s == "SPUS" else "Tech",
        equity=100_000.0,
        held={},
        prices={"SPUS": 40.0, "AAPL": 200.0},
        etf_holdings={"SPUS": {"AAPL": 0.10}},
        max_single_name=0.15,
    )
    # SPUS contributes 0.06 AAPL; direct AAPL trimmed from 0.20 to 0.09 so total = 0.15.
    assert res.weights["AAPL"] == 0.09 or abs(res.weights["AAPL"] - 0.09) < 1e-9
    assert any("look-through" in note for note in res.notes)
