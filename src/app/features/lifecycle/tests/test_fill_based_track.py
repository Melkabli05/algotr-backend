from datetime import UTC, date, datetime
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pandas as pd
import pytest
import sqlalchemy as sa

from app.core.tables import node_fills, node_orders, shadow_orders, strategy_versions
from app.features.lifecycle.gates import Track
from app.features.lifecycle.service import Lifecycle
from app.features.systematic.catalog import STRATEGIES
from app.quant import history


def _closes() -> pd.DataFrame:
    dates = pd.bdate_range("2026-06-01", periods=5)
    return pd.DataFrame({"SPUS": [100.0, 102.0, 104.0, 103.0, 106.0]}, index=dates)


def test_fill_based_track_reconstructs_shadow_nav(database: sa.engine.Engine) -> None:
    closes = _closes()
    since = date(2026, 6, 1)
    with database.begin() as conn:
        # No fills -> None.
        assert Lifecycle.fill_based_track(conn, "s-shadow", "shadow", since, closes, 252) is None

        conn.execute(
            sa.insert(shadow_orders).values(
                time=datetime(2026, 6, 1, 15, 0, tzinfo=UTC),
                strategy="s-shadow",
                version_id="v1",
                symbol="SPUS",
                side="buy",
                qty=Decimal("100"),
                price=Decimal("100"),
                source="arbiter",
            )
        )
        track = Lifecycle.fill_based_track(
            conn, "s-shadow", "shadow", since, closes, 252, initial_capital=10_000.0
        )
    assert track is not None
    # Full $10k invested in SPUS on day 0: NAV tracks 100 -> 102 -> 104 -> 103 -> 106.
    assert len(track.returns) == 4
    assert track.returns.iloc[0] == pytest.approx(0.02)
    assert track.returns.iloc[1] == pytest.approx(2.0 / 102.0)


def test_fill_based_track_reconstructs_canary_nav_with_commission(
    database: sa.engine.Engine,
) -> None:
    closes = _closes()
    since = date(2026, 6, 1)
    with database.begin() as conn:
        now = datetime(2026, 6, 1, 14, 30, tzinfo=UTC)
        conn.execute(
            sa.insert(node_orders).values(
                client_order_id="CMD-1",
                strategy_id="s-canary",
                instrument_id="SPUS.ALPACA",
                side="buy",
                order_type="market",
                quantity=Decimal("100"),
                filled_qty=Decimal("100"),
                status="filled",
                is_open=False,
                is_closed=True,
                created=now,
                updated=now,
            )
        )
        conn.execute(
            sa.insert(node_fills).values(
                trade_id="T-1",
                client_order_id="CMD-1",
                instrument_id="SPUS.ALPACA",
                side="buy",
                quantity=Decimal("100"),
                price=Decimal("100"),
                commission=Decimal("10"),
                time=now,
            )
        )
        track = Lifecycle.fill_based_track(
            conn, "s-canary", "canary", since, closes, 252, initial_capital=10_010.0
        )
    assert track is not None
    # Cash after $10k buy + $10 commission = $0; NAV matches 100 * close.
    assert len(track.returns) == 4
    assert track.returns.iloc[0] == pytest.approx(0.02)


def test_gates_for_prefers_fill_based_track_over_backtest_slice(
    database: sa.engine.Engine,
) -> None:
    closes = _closes()
    spec = STRATEGIES["halal-etf-trend"]
    since_dt = datetime(2026, 6, 1, tzinfo=UTC)
    version_id = uuid4()
    with database.begin() as conn:
        conn.execute(
            sa.insert(strategy_versions).values(
                id=version_id,
                strategy=spec.name,
                code_hash="abc",
                params=spec.model_dump(mode="json"),
                engine="vectorized-daily",
            )
        )
        # Seed shadow fills with 4 return bars; backtest track has flat 0% returns.
        conn.execute(
            sa.insert(shadow_orders).values(
                time=datetime(2026, 6, 1, 15, 0, tzinfo=UTC),
                strategy=spec.name,
                version_id=str(version_id),
                symbol="SPUS",
                side="buy",
                qty=Decimal("100"),
                price=Decimal("100"),
                source="arbiter",
            )
        )
        flat_backtest = Track(pd.Series([0.0] * 5, index=closes.index), 252)
        lc = Lifecycle(lambda s: history.Prices(closes, closes))
        row = SimpleNamespace(stage="shadow", stage_since=since_dt, version_id=version_id)
        evaluated = lc.gates_for(conn, spec, row, flat_backtest, pd.DataFrame(), closes=closes)
    assert evaluated
    # Fill-based track has non-zero metrics (unlike flat 0% backtest slice).
    assert any(g.value is not None and g.value != 0.0 for g in evaluated)


def test_fill_based_track_applies_weekend_fill_on_next_session(
    database: sa.engine.Engine,
) -> None:
    closes = _closes()  # Mon 2026-06-01 .. Fri 2026-06-05
    since = date(2026, 5, 30)  # Saturday before first business session
    with database.begin() as conn:
        conn.execute(
            sa.insert(shadow_orders).values(
                time=datetime(2026, 5, 31, 18, 0, tzinfo=UTC),  # Sunday fill
                strategy="s-weekend",
                version_id="v1",
                symbol="SPUS",
                side="buy",
                qty=Decimal("100"),
                price=Decimal("100"),
                source="arbiter",
            )
        )
        track = Lifecycle.fill_based_track(
            conn, "s-weekend", "shadow", since, closes, 252, initial_capital=10_000.0
        )
    assert track is not None
    # Sunday fill applied on Monday (2026-06-01); NAV tracks 100 -> 102 -> 104 -> 103 -> 106.
    assert len(track.returns) == 4
    assert track.returns.iloc[0] == pytest.approx(0.02)


def test_shadow_gate_never_falls_back_to_backtest_without_forward_fills(
    database: sa.engine.Engine,
) -> None:
    closes = _closes()
    spec = STRATEGIES["halal-etf-trend"]
    version_id = uuid4()
    with database.begin() as conn:
        conn.execute(
            sa.insert(strategy_versions).values(
                id=version_id,
                strategy=spec.name,
                code_hash="no-fills",
                params=spec.model_dump(mode="json"),
                engine="vectorized-daily",
            )
        )
        lifecycle = Lifecycle(lambda _spec: history.Prices(closes, closes))
        row = SimpleNamespace(
            stage="shadow", stage_since=datetime(2026, 6, 1, tzinfo=UTC), version_id=version_id
        )
        backtest_track = Track(
            pd.Series([0.01] * 100, index=pd.bdate_range("2026-06-01", periods=100)), 252
        )
        found = lifecycle.gates_for(conn, spec, row, backtest_track, pd.DataFrame(), closes=closes)
    assert len(found) == 1
    assert found[0].passed is False
    assert "backtest fallback is prohibited" in found[0].detail
