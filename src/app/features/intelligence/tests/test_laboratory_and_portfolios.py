from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.core.broker import get_crypto_data_client, get_stock_data_client
from app.core.tables import compliance_verdicts
from app.features.compliance import router as comp_router
from app.features.intelligence import laboratory, portfolios
from app.features.intelligence import router as intel_router
from app.features.intelligence.portfolios import PortfolioCreateRequest
from app.features.systematic.catalog import STRATEGIES
from app.main import app
from app.quant import history


def _prices(
    symbols: list[str], drift: float = 0.001, n: int = 440, seed: int = 7
) -> history.Prices:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    closes = {}
    opens = {}
    for sym in symbols:
        rets = drift + rng.normal(0.0, 0.01, size=n)
        close = 100.0 * np.cumprod(1.0 + rets)
        closes[sym] = close
        opens[sym] = close * 0.999
    return history.Prices(pd.DataFrame(closes, index=dates), pd.DataFrame(opens, index=dates))


@pytest.fixture
def client(database: sa.engine.Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    @contextmanager
    def test_tx() -> Iterator[sa.Connection]:
        with database.begin() as conn:
            yield conn

    monkeypatch.setattr(intel_router, "transaction", test_tx)
    monkeypatch.setattr(comp_router, "transaction", test_tx)
    app.dependency_overrides[get_stock_data_client] = lambda: object()
    app.dependency_overrides[get_crypto_data_client] = lambda: object()
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_stock_data_client, None)
        app.dependency_overrides.pop(get_crypto_data_client, None)


def test_digital_market_laboratory_is_deterministic_and_ranks_competitors() -> None:
    specs = [STRATEGIES["halal-etf-trend"], STRATEGIES["halal-multi-trend"]]
    prices = _prices(["SPUS", "HLAL", "UMMA", "SPSK"], drift=0.0015, n=460, seed=19)
    r1 = laboratory.run_laboratory(specs, prices.closes, opens=prices.opens, fee_bps=10.0)
    r2 = laboratory.run_laboratory(specs, prices.closes, opens=prices.opens, fee_bps=10.0)
    assert r1 == r2
    assert len(r1.competitors) == 2
    assert [c.rank for c in r1.competitors] == [1, 2]
    assert r1.sessions > 100
    assert r1.pbo is not None
    assert r1.trial_count == len(specs)


def test_multi_portfolio_isolation_and_policy_enforcement(database: sa.engine.Engine) -> None:
    with database.begin() as conn:
        p = portfolios.create_portfolio(
            conn,
            PortfolioCreateRequest(
                name="conservative-waqf",
                shariah_standard="AAOIFI_21",
                capital_usd=250_000.0,
                max_gross=0.80,
                max_single_name=0.15,
                cash_reserve_ratio=0.25,
                allowed_strategies=["halal-etf-trend"],
            ),
        )
        assert p.name == "conservative-waqf"
        assert len(portfolios.list_portfolios(conn)) == 1

        ok = portfolios.check_portfolio_policy(
            conn,
            "conservative-waqf",
            strategy="halal-etf-trend",
            proposed_weight=0.15,
            current_gross=0.55,
        )
        assert ok.allowed is True
        assert ok.effective_gross_cap == pytest.approx(0.75)

        bad_strat = portfolios.check_portfolio_policy(
            conn,
            "conservative-waqf",
            strategy="crypto-trend",
            proposed_weight=0.10,
            current_gross=0.10,
        )
        assert bad_strat.allowed is False

        bad_gross = portfolios.check_portfolio_policy(
            conn,
            "conservative-waqf",
            strategy="halal-etf-trend",
            proposed_weight=0.15,
            current_gross=0.70,
        )
        assert bad_gross.allowed is False


def test_remaining_ecosystem_and_audit_report_routes(
    client: TestClient,
    database: sa.engine.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = _prices(["SPUS", "HLAL", "UMMA", "SPSK"], drift=-0.001, n=460, seed=3)
    monkeypatch.setattr(history, "cached_prices", lambda s, c, names: prices)
    monkeypatch.setattr(history, "cached_closes", lambda s, c, names: prices.closes)

    # 1. Missing PBO evidence is inconclusive, not a rejected experiment to archive.
    rf = client.post(
        "/intelligence/research-factory",
        json={
            "strategy_name": "halal-etf-trend",
            "archive_on_reject": True,
            "hypothesis": "Negative drift test",
        },
    )
    assert rf.status_code == 200
    rf_body = rf.json()
    assert rf_body["approved"] is False
    assert rf_body["verdict"] == "inconclusive"
    assert rf_body["archived_graveyard_id"] is None

    # Second run must not see a fabricated graveyard hit.
    rf2 = client.post(
        "/intelligence/research-factory",
        json={"strategy_name": "halal-etf-trend"},
    )
    assert rf2.status_code == 200
    assert rf2.json()["prior_graveyard_hits"] == 0

    # 2. Event study route.
    evt_dates = [prices.closes.index[idx].date().isoformat() for idx in (100, 160, 220, 280, 340)]
    ev = client.post(
        "/intelligence/events",
        json={"symbol": "SPUS", "benchmark": "HLAL", "event_dates": evt_dates},
    )
    assert ev.status_code == 200
    assert ev.json()["event_count"] == 5

    # 3. Model uncertainty route.
    unc = client.post(
        "/intelligence/uncertainty",
        json={
            "predictions": [0.02, 0.021, 0.019],
            "training_features": [[0.0, 0.0], [1.0, 0.5], [-1.0, -0.5], [0.2, -0.3]],
            "point_features": [0.1, 0.1],
        },
    )
    assert unc.status_code == 200
    assert unc.json()["reliable"] is True

    # 4. Cash-flow planning route.
    cf = client.post(
        "/intelligence/cash-flow",
        json={
            "initial_capital": 100_000.0,
            "annual_return": 0.07,
            "annual_vol": 0.12,
            "monthly_contribution": 500.0,
            "months": 24,
        },
    )
    assert cf.status_code == 200
    assert cf.json()["required_reserve_usd"] == pytest.approx(10_000.0)

    # 5. Knowledge graph route with blast radius.
    kg = client.post(
        "/intelligence/knowledge-graph",
        json={
            "strategy_weights": {"s1": {"SPUS": 0.50}},
            "etf_holdings": {"SPUS": {"AAPL": 0.12}},
            "blast_from": "instrument:AAPL",
            "max_hops": 2,
        },
    )
    assert kg.status_code == 200
    assert kg.json()["graph"]["node_count"] >= 3
    assert any(h["target_id"] == "strategy:s1" for h in kg.json()["blast_radius"])

    # 6. Digital Market Laboratory route.
    lab = client.post(
        "/intelligence/laboratory",
        json={"strategies": ["halal-etf-trend", "halal-multi-trend"], "fee_bps": 10.0},
    )
    assert lab.status_code == 200
    assert len(lab.json()["competitors"]) == 2

    # 7. Multi-Portfolio routes.
    pf = client.post(
        "/intelligence/portfolios",
        json={
            "name": "growth-waqf",
            "capital_usd": 500_000.0,
            "allowed_strategies": ["halal-etf-trend"],
        },
    )
    assert pf.status_code == 200
    dup_pf = client.post(
        "/intelligence/portfolios",
        json={
            "name": "growth-waqf",
            "capital_usd": 100_000.0,
        },
    )
    assert dup_pf.status_code == 409
    assert len(client.get("/intelligence/portfolios").json()) == 1
    chk = client.post(
        "/intelligence/portfolios/growth-waqf/check-policy",
        json={"strategy": "halal-etf-trend", "proposed_weight": 0.10, "current_gross": 0.20},
    )
    assert chk.status_code == 200
    assert chk.json()["allowed"] is True

    # 8. Shariah financial audit report route.
    with database.begin() as conn:
        conn.execute(
            sa.insert(compliance_verdicts).values(
                symbol="AAPL",
                standard="AAOIFI_21",
                as_of=date(2026, 6, 30),
                status="compliant",
                allowed=True,
                business_passed=True,
                source="edgar",
                rationale="Passed",
            )
        )
        conn.execute(
            sa.insert(compliance_verdicts).values(
                symbol="XYZ",
                standard="AAOIFI_21",
                as_of=date(2026, 6, 30),
                status="breached_freeze_buys",
                allowed=False,
                business_passed=False,
                source="edgar",
                rationale="Prohibited business",
            )
        )
    ar = client.get("/compliance/audit-report?standard=AAOIFI_21")
    assert ar.status_code == 200
    ar_body = ar.json()
    assert ar_body["compliant_count"] == 1
    assert ar_body["breached_count"] == 1
    assert ar_body["non_compliant_symbols"] == ["XYZ"]

    # 9. Counterfactual returns 422 cleanly when price history lookup fails.
    from app.core.tables import decisions

    with database.begin() as conn:
        from uuid import uuid4

        conn.execute(
            sa.insert(decisions).values(
                id=uuid4(),
                as_of=date(2026, 6, 1),
                instrument="MISSING",
                strategy="s1",
                action="authorize",
                authorized=True,
                proposed_weight=0.10,
                payload={},
            )
        )

    def raise_short(*args: object, **kwargs: object) -> pd.DataFrame:
        raise history.NotEnoughHistoryError("Not enough history for MISSING")

    monkeypatch.setattr(history, "cached_closes", raise_short)
    cf_err = client.post("/intelligence/counterfactual", json={"horizon_days": 5})
    assert cf_err.status_code == 422

    # 10. Regime-conditioned Bayesian / Thompson strategy selection route.
    monkeypatch.setattr(history, "cached_closes", lambda s, c, names: prices.closes)
    bma_resp = client.post(
        "/intelligence/select-strategies",
        json={"strategies": ["halal-etf-trend", "halal-multi-trend"], "method": "bma"},
    )
    assert bma_resp.status_code == 200
    assert sum(bma_resp.json()["weights"].values()) == pytest.approx(1.0)

    th_resp = client.post(
        "/intelligence/select-strategies",
        json={
            "strategies": ["halal-etf-trend", "halal-multi-trend"],
            "method": "thompson",
            "floor": 0.1,
        },
    )
    assert th_resp.status_code == 200
    assert sum(th_resp.json()["weights"].values()) == pytest.approx(1.0)
