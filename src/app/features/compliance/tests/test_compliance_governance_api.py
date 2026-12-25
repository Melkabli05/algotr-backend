from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.core.broker import get_trading_client
from app.features.compliance import router as comp_router
from app.features.portfolio import service as portfolio_service
from app.main import app


@pytest.fixture
def client(database: sa.engine.Engine, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    @contextmanager
    def test_tx() -> Iterator[sa.Connection]:
        with database.begin() as conn:
            yield conn

    monkeypatch.setattr(comp_router, "transaction", test_tx)
    app.dependency_overrides[get_trading_client] = lambda: object()
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_trading_client, None)


def test_compliance_evaluate_history_and_impact(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok_resp = client.post(
        "/compliance/evaluate",
        json={
            "standard": "AAOIFI_21",
            "source": "edgar",
            "persist": True,
            "snapshot": {
                "symbol": "AAPL",
                "as_of": "2026-06-30",
                "total_revenue": 1000.0,
                "impure_income": 5.0,
                "interest_bearing_debt": 100.0,
                "cash_and_interest_securities": 100.0,
                "accounts_receivable": 50.0,
                "denominator_value": 1000.0,
                "activities": ["consumer_electronics"],
            },
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["allowed"] is True
    assert ok_resp.json()["status"] == "compliant"

    bad_resp = client.post(
        "/compliance/evaluate",
        json={
            "standard": "AAOIFI_21",
            "source": "edgar",
            "persist": True,
            "snapshot": {
                "symbol": "BADCO",
                "as_of": "2026-06-30",
                "total_revenue": 1000.0,
                "impure_income": 200.0,
                "interest_bearing_debt": 600.0,
                "cash_and_interest_securities": 100.0,
                "accounts_receivable": 50.0,
                "denominator_value": 1000.0,
                "activities": [],
            },
        },
    )
    assert bad_resp.status_code == 200
    assert bad_resp.json()["allowed"] is False

    hist = client.get("/compliance/verdicts/AAPL?standard=AAOIFI_21&as_of=2026-07-01")
    assert hist.status_code == 200
    rows = hist.json()
    assert len(rows) == 1
    assert rows[0]["symbol"] == "AAPL"
    assert rows[0]["allowed"] is True
    assert rows[0]["as_of"] == date(2026, 6, 30).isoformat()

    fake_positions = [
        SimpleNamespace(symbol="AAPL", market_value=10_000.0, asset_class="us_equity"),
        SimpleNamespace(symbol="BADCO", market_value=5_000.0, asset_class="us_equity"),
        SimpleNamespace(symbol="UNSC", market_value=2_000.0, asset_class="us_equity"),
    ]
    monkeypatch.setattr(portfolio_service, "list_positions", lambda trading: fake_positions)

    impact = client.get("/compliance/impact?standard=AAOIFI_21&as_of=2026-07-01")
    assert impact.status_code == 200
    by_sym = {item["symbol"]: item for item in impact.json()}
    assert by_sym["AAPL"]["action_required"] == "none"
    assert by_sym["BADCO"]["action_required"] == "freeze_buys"
    assert by_sym["UNSC"]["status"] == "unscreened"
    assert by_sym["UNSC"]["action_required"] == "freeze_buys"
