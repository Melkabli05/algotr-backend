from collections.abc import Iterator
from decimal import Decimal
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.features.ledger import purification
from app.features.ledger.router import get_ledger
from app.main import app


def test_per_share_statement_computes_and_tracks_missing() -> None:
    stmt = purification.per_share_statement(
        shares_held={"AAPL": Decimal("100"), "MSFT": Decimal("50"), "ZERO": Decimal("0")},
        impure_per_share={"AAPL": Decimal("0.12")},
        year=2026,
    )
    assert stmt.methodology == "AAOIFI_21_PER_SHARE"
    assert stmt.year == 2026
    assert stmt.owed == Decimal("12.00")
    assert stmt.missing == ["MSFT"]
    assert {r.symbol for r in stmt.rows} == {"AAPL", "MSFT"}


@pytest.fixture
def client() -> Iterator[TestClient]:
    fake_ledger = SimpleNamespace(
        holdings=lambda method: [
            SimpleNamespace(symbol="AAPL", qty=100.0),
            SimpleNamespace(symbol="SPUS", qty=20.0),
        ]
    )
    app.dependency_overrides[get_ledger] = lambda: fake_ledger
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_ledger, None)


def test_aaoifi_per_share_endpoint_uses_holdings_and_override(client: TestClient) -> None:
    from_holdings = client.post(
        "/ledger/purification/aaoifi-per-share",
        json={"year": 2026, "impure_per_share": {"AAPL": "0.15", "SPUS": "0.05"}},
    )
    assert from_holdings.status_code == 200
    body = from_holdings.json()
    assert Decimal(body["owed"]) == Decimal("16.00")
    assert body["missing"] == []

    override = client.post(
        "/ledger/purification/aaoifi-per-share",
        json={
            "year": 2026,
            "impure_per_share": {"NVDA": "0.08"},
            "shares_override": {"NVDA": "25"},
        },
    )
    assert override.status_code == 200
    assert Decimal(override.json()["owed"]) == Decimal("2.00")
