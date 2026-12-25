from collections.abc import Iterator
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
    model_drift,
    order_commands,
    trading_state,
)
from app.features.intelligence import router as intel_router
from app.features.intelligence import service
from app.main import app
from app.quant import history


def _synthetic_prices(symbols: list[str], n: int = 160, seed: int = 7) -> history.Prices:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    closes = {}
    opens = {}
    for sym in symbols:
        rets = 0.001 + rng.normal(0.0, 0.01, size=n)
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


def test_get_regime_returns_snapshot(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    prices = _synthetic_prices(["SPUS"])
    monkeypatch.setattr(history, "cached_closes", lambda s, c, names: prices.closes)
    response = client.get("/intelligence/regime?symbol=SPUS")
    assert response.status_code == 200
    body = response.json()
    assert body["dominant_regime"] in {"trending", "ranging", "volatile"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-6
    assert 0.0 <= body["uncertainty"] <= 1.0


def test_allocate_returns_bounded_simplex_and_rejects_unknown(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        history,
        "cached_prices",
        lambda s, c, names: _synthetic_prices(list(names), n=420),
    )
    monkeypatch.setattr(
        history,
        "cached_closes",
        lambda s, c, names: _synthetic_prices(list(names), n=420).closes,
    )
    bad = client.post("/intelligence/allocate", json={"strategies": ["does-not-exist"]})
    assert bad.status_code == 422

    ok = client.post(
        "/intelligence/allocate",
        json={"strategies": ["halal-etf-trend", "halal-multi-trend"], "method": "hrp"},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["method"] == "hrp"
    assert 0.0 < body["gross_exposure"] <= 1.0 + 1e-9
    assert sum(body["weights"].values()) <= 1.0 + 1e-9


def test_stress_endpoint_returns_report_and_rejects_empty(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        history,
        "cached_closes",
        lambda s, c, names: _synthetic_prices(list(names), n=200).closes,
    )
    empty = client.post("/intelligence/stress", json={"weights": {}})
    assert empty.status_code == 422

    ok = client.post(
        "/intelligence/stress",
        json={"weights": {"SPUS": 0.5, "HLAL": 0.5}, "correlation_shock": 0.90},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["stressed_annual_vol"] >= body["base_annual_vol"]
    assert body["stressed_var_99_1d"] > 0.0


def test_collect_evidence_reads_persisted_state(
    client: TestClient,
    database: sa.engine.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with database.begin() as conn:
        conn.execute(sa.insert(trading_state).values(id=1, halted=True, reason="Daily loss limit"))
        conn.execute(
            sa.insert(breakers).values(
                name="portfolio-dd",
                level="portfolio",
                state="open",
                reason="Drawdown breach",
                trips=2,
            )
        )
        conn.execute(
            sa.insert(order_commands).values(
                id=uuid4(),
                kind="submit",
                payload={"symbol": "XYZ"},
                source="manual",
                status="denied",
                error="Fails Shariah screen",
            )
        )
        conn.execute(
            sa.insert(model_drift).values(
                subject="halal-etf-trend",
                kind="statistical",
                metric="page_hinkley_decay",
                value=12.5,
                threshold=10.0,
                drift_severity="high",
                detail="Decay detected",
            )
        )
        conn.execute(
            sa.insert(compliance_verdicts).values(
                symbol="AAPL",
                standard="AAOIFI_21",
                as_of=date(2026, 6, 30),
                status="compliant",
                allowed=True,
                business_passed=True,
                source="edgar",
                rationale="All checks passed",
            )
        )

    from contextlib import contextmanager

    @contextmanager
    def test_tx() -> Iterator[sa.Connection]:
        with database.connect() as conn:
            yield conn

    monkeypatch.setattr(intel_router, "transaction", test_tx)
    response = client.get("/intelligence/evidence?limit=5")
    assert response.status_code == 200
    body = response.json()
    assert body["halted"] is True
    assert body["halt_reason"] == "Daily loss limit"
    assert len(body["active_breakers"]) == 1
    assert len(body["recent_rejections"]) == 1
    assert len(body["recent_drift"]) == 1
    assert len(body["recent_compliance_verdicts"]) == 1
    assert body["recent_arbiter"] is None
    assert body["recent_decisions"] == []
    assert isinstance(service.collect_evidence, object)


def test_digital_twin_endpoint_returns_report_and_rejects_empty(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        history,
        "cached_closes",
        lambda s, c, names: _synthetic_prices(list(names), n=180).closes,
    )
    empty = client.post("/intelligence/digital-twin", json={"weights": {}})
    assert empty.status_code == 422

    ok = client.post(
        "/intelligence/digital-twin",
        json={"weights": {"SPUS": 0.6, "SPSK": 0.4}, "paths": 300, "seed": 5},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert len(body["what_ifs"]) == 5
    assert body["distribution"]["paths"] == 300
    assert body["gross_exposure"] == pytest.approx(1.0)


def test_evaluate_decision_gates_and_persists_records(
    client: TestClient,
    database: sa.engine.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager

    prices = _synthetic_prices(["SPUS", "SPSK"], n=180)
    monkeypatch.setattr(history, "cached_closes", lambda s, c, names: prices.closes)

    @contextmanager
    def test_tx() -> Iterator[sa.Connection]:
        with database.begin() as conn:
            yield conn

    monkeypatch.setattr(intel_router, "transaction", test_tx)

    # 1. Fail-closed reject when no Shariah verdict exists.
    unscreened = client.post(
        "/intelligence/evaluate-decision",
        json={
            "instrument": "SPUS",
            "strategy": "halal-etf-trend",
            "proposed_weight": 0.10,
            "as_of": "2026-07-01",
        },
    )
    assert unscreened.status_code == 200
    u_body = unscreened.json()
    assert u_body["action"] == "reject"
    assert u_body["authorized"] is False
    assert u_body["shariah_assessment"]["status"] == "unscreened"

    # Seed compliant point-in-time verdict for SPUS.
    with database.begin() as conn:
        conn.execute(
            sa.insert(compliance_verdicts).values(
                symbol="SPUS",
                standard="AAOIFI_21",
                as_of=date(2026, 6, 30),
                status="compliant",
                allowed=True,
                business_passed=True,
                source="edgar",
                rationale="Passed AAOIFI 21 screen",
            )
        )

    # 2. Do nothing when uncertainty exceeds ceiling.
    uncertain = client.post(
        "/intelligence/evaluate-decision",
        json={
            "instrument": "SPUS",
            "strategy": "halal-etf-trend",
            "proposed_weight": 0.10,
            "uncertainty_override": 0.92,
            "max_uncertainty": 0.85,
            "as_of": "2026-07-01",
        },
    )
    assert uncertain.status_code == 200
    assert uncertain.json()["action"] == "do_nothing"
    assert uncertain.json()["authorized"] is False

    # 3. Reject when proposed + current violates 100% cash-only gross cap.
    levered = client.post(
        "/intelligence/evaluate-decision",
        json={
            "instrument": "SPUS",
            "strategy": "halal-etf-trend",
            "proposed_weight": 0.20,
            "current_weights": {"SPSK": 0.90},
            "uncertainty_override": 0.20,
            "max_single_name": 1.0,
            "as_of": "2026-07-01",
        },
    )
    assert levered.status_code == 200
    l_body = levered.json()
    assert l_body["action"] == "reject"
    assert l_body["risk_assessment"]["approved"] is False

    # 4. Authorize valid decision and verify it persists to /decisions & /evidence.
    auth = client.post(
        "/intelligence/evaluate-decision",
        json={
            "instrument": "SPUS",
            "strategy": "halal-etf-trend",
            "proposed_weight": 0.10,
            "uncertainty_override": 0.25,
            "cost_bps": 10.0,
            "as_of": "2026-07-01",
        },
    )
    assert auth.status_code == 200
    a_body = auth.json()
    assert a_body["action"] == "authorize"
    assert a_body["authorized"] is True
    assert a_body["transaction_cost_drag"] == pytest.approx(0.10 * 10.0 / 10_000.0)

    listed = client.get("/intelligence/decisions?limit=10")
    assert listed.status_code == 200
    items = listed.json()
    assert len(items) == 4
    assert {item["action"] for item in items} == {"reject", "do_nothing", "authorize"}

    ev = client.get("/intelligence/evidence?limit=5")
    assert ev.status_code == 200
    assert len(ev.json()["recent_decisions"]) == 4


def test_opportunities_and_command_center_endpoints(
    client: TestClient,
    database: sa.engine.Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import contextmanager

    prices = _synthetic_prices(["SPUS", "HLAL", "SPSK"], n=180)
    monkeypatch.setattr(history, "cached_closes", lambda s, c, names: prices.closes)

    @contextmanager
    def test_tx() -> Iterator[sa.Connection]:
        with database.begin() as conn:
            yield conn

    monkeypatch.setattr(intel_router, "transaction", test_tx)

    opp = client.post(
        "/intelligence/opportunities",
        json={"symbols": ["SPUS", "HLAL"], "benchmark": "SPSK", "min_history": 60, "top_k": 10},
    )
    assert opp.status_code == 200
    assert isinstance(opp.json(), list)

    cc = client.get("/intelligence/command-center?benchmark=SPUS&limit=5")
    assert cc.status_code == 200
    body = cc.json()
    assert body["benchmark"] == "SPUS"
    assert body["regime"] is not None
    assert body["active_breaker_count"] == 0
    assert body["recent_decision_count"] == 0


def test_tail_risk_and_execution_cost_endpoints(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    prices = _synthetic_prices(["SPUS", "HLAL"], n=220)
    monkeypatch.setattr(history, "cached_closes", lambda s, c, names: prices.closes)

    tr = client.post(
        "/intelligence/tail-risk",
        json={"symbol": "SPUS", "benchmark": "HLAL"},
    )
    assert tr.status_code == 200
    tr_body = tr.json()
    assert tr_body["evt"]["expected_shortfall_99"] >= tr_body["evt"]["var_99"]
    assert 0.0 <= tr_body["dependence"]["student_t_lower_tail"] <= 1.0

    ec = client.post(
        "/intelligence/execution-cost",
        json={
            "symbol": "SPUS",
            "order_notional": 25_000.0,
            "adv_notional": 5_000_000.0,
            "spread_bps": 4.0,
        },
    )
    assert ec.status_code == 200
    ec_body = ec.json()
    assert ec_body["total_cost_bps"] > 2.0
    assert ec_body["total_cost_usd"] > 0.0
