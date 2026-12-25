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
    assert isinstance(service.collect_evidence, object)
