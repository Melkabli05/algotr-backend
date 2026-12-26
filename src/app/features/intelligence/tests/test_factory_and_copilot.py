from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.core.broker import get_crypto_data_client, get_stock_data_client
from app.core.tables import (
    breakers,
    compliance_verdicts,
    decisions,
    model_drift,
    order_commands,
    strategy_health,
    trading_state,
)
from app.features.intelligence import copilot, factory
from app.features.intelligence import router as intel_router
from app.features.intelligence.copilot import CopilotQuestion
from app.features.intelligence.factory import AcceptanceThresholds
from app.features.systematic.catalog import STRATEGIES
from app.main import app
from app.quant import history


def _trend_prices(symbols: list[str], drift: float, n: int = 420, seed: int = 11) -> history.Prices:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n)
    closes = {}
    opens = {}
    for sym in symbols:
        rets = drift + rng.normal(0.0, 0.008, size=n)
        close = 100.0 * np.cumprod(1.0 + rets)
        closes[sym] = close
        opens[sym] = close * 0.999
    return history.Prices(pd.DataFrame(closes, index=dates), pd.DataFrame(opens, index=dates))


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_stock_data_client] = lambda: object()
    app.dependency_overrides[get_crypto_data_client] = lambda: object()
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_stock_data_client, None)
        app.dependency_overrides.pop(get_crypto_data_client, None)


def test_run_experiment_approves_strong_trend_and_rejects_weak_series() -> None:
    spec = STRATEGIES["halal-etf-trend"]
    strong = _trend_prices(spec.universe, drift=0.0025, n=480, seed=3)
    approved = factory.run_experiment(
        spec,
        strong.closes,
        opens=strong.opens,
        train_fraction=0.50,
        trials=5,
        pbo=0.10,
        thresholds=AcceptanceThresholds(
            min_oos_sharpe=0.50,
            max_drawdown=0.25,
            min_dsr=0.80,
            min_oos_days=60,
        ),
    )
    assert approved.approved is True
    assert approved.verdict == "approved"
    assert approved.reasons == []
    assert approved.pbo == pytest.approx(0.10)
    assert approved.regime_breakdown

    weak = _trend_prices(spec.universe, drift=-0.002, n=480, seed=9)
    rejected = factory.run_experiment(
        spec,
        weak.closes,
        opens=weak.opens,
        train_fraction=0.50,
        trials=5,
        pbo=0.10,
    )
    assert rejected.approved is False
    assert rejected.verdict == "rejected"
    assert len(rejected.reasons) >= 1


def test_copilot_intents_answer_from_persisted_evidence_with_citations(
    database: sa.engine.Engine,
) -> None:
    dec_id = uuid4()
    cmd_id = uuid4()
    with database.begin() as conn:
        conn.execute(sa.insert(trading_state).values(id=1, halted=True, reason="Loss cap"))
        conn.execute(
            sa.insert(breakers).values(
                name="system", level="system", state="open", reason="Daily loss", trips=1
            )
        )
        conn.execute(
            sa.insert(order_commands).values(
                id=cmd_id,
                kind="submit",
                payload={"symbol": "XYZ"},
                source="manual",
                status="denied",
                error="Unscreened symbol",
            )
        )
        conn.execute(
            sa.insert(model_drift).values(
                subject="halal-etf-trend",
                kind="statistical",
                metric="psi",
                value=0.35,
                threshold=0.20,
                drift_severity="high",
                detail="Feature shift",
            )
        )
        conn.execute(
            sa.insert(strategy_health).values(
                subject="halal-etf-trend",
                failure_type="statistical",
                factor=0.5,
                reason="Sharpe decay",
                since=sa.func.now(),
                updated=sa.func.now(),
            )
        )
        conn.execute(
            sa.insert(compliance_verdicts).values(
                symbol="SPUS",
                standard="AAOIFI_21",
                as_of=date(2026, 6, 30),
                status="compliant",
                allowed=True,
                business_passed=True,
                source="edgar",
                rationale="All ratios passed",
            )
        )
        conn.execute(
            sa.insert(decisions).values(
                id=dec_id,
                as_of=date(2026, 7, 1),
                instrument="SPUS",
                strategy="halal-etf-trend",
                action="authorize",
                authorized=True,
                proposed_weight=0.10,
                payload={"explanation": "Authorized SPUS in trending regime."},
            )
        )

    with database.connect() as conn:
        a_shariah = copilot.answer_question(
            conn, CopilotQuestion(question="Is SPUS Shariah compliant?", symbol="SPUS")
        )
        assert a_shariah.intent == "shariah_status"
        assert "verdict:SPUS:2026-06-30" in a_shariah.citations

        a_rej = copilot.answer_question(
            conn, CopilotQuestion(question="Why was my order rejected?")
        )
        assert a_rej.intent == "why_rejected"
        assert f"command:{cmd_id}" in a_rej.citations

        a_health = copilot.answer_question(
            conn, CopilotQuestion(question="Which strategies deteriorated from drift?")
        )
        assert a_health.intent == "strategy_health"
        assert "health:halal-etf-trend" in a_health.citations
        assert "drift:halal-etf-trend:psi" in a_health.citations

        a_risk = copilot.answer_question(
            conn, CopilotQuestion(question="What is our portfolio risk?")
        )
        assert a_risk.intent == "portfolio_risk"
        assert "breaker:system" in a_risk.citations
        assert "trading_halted=True" in a_risk.answer

        a_enter = copilot.answer_question(
            conn, CopilotQuestion(question="Why did we enter this position?", symbol="SPUS")
        )
        assert a_enter.intent == "why_entered"
        assert f"decision:{dec_id}" in a_enter.citations

        a_sum = copilot.answer_question(conn, CopilotQuestion(question="Overview please"))
        assert a_sum.intent == "summary"
        assert "halted=True" in a_sum.answer


def test_research_factory_and_copilot_routes(
    client: TestClient,
    database: sa.engine.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prices = _trend_prices(["SPUS", "HLAL", "UMMA", "SPSK"], drift=0.002, n=420)
    monkeypatch.setattr(history, "cached_prices", lambda s, c, names: prices)
    monkeypatch.setattr(history, "cached_closes", lambda s, c, names: prices.closes)

    @contextmanager
    def test_tx() -> Iterator[sa.Connection]:
        with database.begin() as conn:
            yield conn

    monkeypatch.setattr(intel_router, "transaction", test_tx)

    bad = client.post("/intelligence/research-factory", json={"strategy_name": "nope"})
    assert bad.status_code == 422

    missing = client.post("/intelligence/research-factory", json={})
    assert missing.status_code == 422

    rf = client.post(
        "/intelligence/research-factory",
        json={"strategy_name": "halal-etf-trend", "benchmark": "SPUS"},
    )
    assert rf.status_code == 200
    assert rf.json()["verdict"] == "inconclusive"
    assert rf.json()["approved"] is False
    assert rf.json()["pbo"] is None

    cp = client.post("/intelligence/copilot/ask", json={"question": "Show system status"})
    assert cp.status_code == 200
    assert cp.json()["intent"] == "summary"


def test_research_factory_rejects_missing_multiple_testing_and_pbo_evidence() -> None:
    spec = STRATEGIES["halal-etf-trend"]
    prices = _trend_prices(spec.universe, drift=0.0025, n=480, seed=3)
    verdict = factory.run_experiment(
        spec,
        prices.closes,
        opens=prices.opens,
        train_fraction=0.50,
        trials=1,
        pbo=None,
        thresholds=AcceptanceThresholds(
            min_oos_sharpe=0.0, max_drawdown=1.0, min_dsr=0.0, min_oos_days=60
        ),
    )
    assert verdict.approved is False
    assert verdict.pbo is None
    assert verdict.trial_count == 1
    assert any("fewer than two registered trials" in reason for reason in verdict.reasons)
    assert any("PBO unavailable" in reason for reason in verdict.reasons)
