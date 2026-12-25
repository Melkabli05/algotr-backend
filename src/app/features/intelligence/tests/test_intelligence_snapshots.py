"""Tests for canonical server-derived intelligence snapshot endpoints."""

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.core.broker import get_crypto_data_client, get_stock_data_client
from app.core.tables import compliance
from app.features.intelligence import router as intel_router
from app.main import app
from app.quant import history


def _synthetic_prices(symbols: list[str], n: int = 440, seed: int = 11) -> history.Prices:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    closes = {}
    opens = {}
    for idx, sym in enumerate(symbols):
        drift = 0.0008 + idx * 0.0002
        rets = drift + rng.normal(0.0, 0.012, size=n)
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
    app.dependency_overrides[get_stock_data_client] = lambda: object()
    app.dependency_overrides[get_crypto_data_client] = lambda: object()
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(get_stock_data_client, None)
        app.dependency_overrides.pop(get_crypto_data_client, None)


def test_knowledge_graph_snapshot_uses_catalog_and_compliance(
    client: TestClient, database: sa.engine.Engine
) -> None:
    with database.begin() as conn:
        conn.execute(
            sa.insert(compliance).values(
                symbol="SPUS",
                allowed=True,
                reason="Compliant ETF",
            )
        )
    resp = client.get(
        "/intelligence/knowledge-graph/snapshot", params={"blast_from": "instrument:SPUS"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["graph"]["node_count"] > 0
    assert body["graph"]["edge_count"] > 0
    node_ids = {n["id"] for n in body["graph"]["nodes"]}
    assert "instrument:SPUS" in node_ids
    assert isinstance(body["blast_radius"], list)
    assert len(body["blast_radius"]) > 0


def test_capacity_snapshot_happy_and_unknown_strategy(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        history,
        "cached_prices",
        lambda _s, _c, syms: _synthetic_prices(list(syms)),
    )
    ok = client.get("/intelligence/capacity/halal-etf-trend", params={"adv_notional": 5_000_000})
    assert ok.status_code == 200
    body = ok.json()
    assert body["adv_notional"] == 5_000_000
    assert len(body["curve"]) > 0

    missing = client.get("/intelligence/capacity/does-not-exist")
    assert missing.status_code == 422


def test_marketplace_snapshot_happy_and_empty_history(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        history,
        "cached_prices",
        lambda _s, _c, syms: _synthetic_prices(list(syms)),
    )
    ok = client.get(
        "/intelligence/marketplace/snapshot",
        params={"total_capital_usd": 100_000, "min_net_sharpe": -1.0},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["total_capital_usd"] == 100_000
    assert body["cash_reserve_usd"] >= 0.0
    assert len(body["allocated_usd"]) > 0

    def _fail(*_args: object, **_kwargs: object) -> history.Prices:
        raise history.NotEnoughHistoryError("no bars")

    monkeypatch.setattr(history, "cached_prices", _fail)
    empty = client.get("/intelligence/marketplace/snapshot")
    assert empty.status_code == 422


def test_opportunities_snapshot_returns_freshness_metadata(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        history,
        "cached_closes",
        lambda _s, _c, syms: _synthetic_prices(list(syms)).closes,
    )
    resp = client.get("/intelligence/opportunities/snapshot", params={"benchmark": "SPUS"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["benchmark"] == "SPUS"
    assert body["universe_size"] >= 1
    assert body["generated_at"]
    assert body["data_as_of"] is not None
    assert isinstance(body["opportunities"], list)
