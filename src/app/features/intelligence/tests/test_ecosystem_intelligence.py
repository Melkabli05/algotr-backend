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
from app.core.tables import compliance_verdicts, decisions
from app.features.intelligence import counterfactual, graveyard, replay, roles
from app.features.intelligence import router as intel_router
from app.features.intelligence.graveyard import GraveyardRecordRequest
from app.features.intelligence.roles import RoleDispatchRequest
from app.features.systematic.catalog import STRATEGIES
from app.main import app
from app.quant import history


def _prices(symbols: list[str], n: int = 420, seed: int = 5) -> history.Prices:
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


def test_deterministic_replay_produces_identical_manifest() -> None:
    spec = STRATEGIES["halal-etf-trend"]
    prices = _prices(spec.universe, n=420, seed=13)
    m1 = replay.deterministic_replay(spec, prices.closes, opens=prices.opens)
    m2 = replay.deterministic_replay(spec, prices.closes, opens=prices.opens)
    assert m1.manifest_sha256 == m2.manifest_sha256
    assert m1.spec_hash == m2.spec_hash
    assert m1.sessions > 0

    # Zero intraday look-ahead: changing only the final day's close must not change
    # any open-fill order placed on or before that day.
    perturbed_closes = prices.closes.copy()
    perturbed_closes.iloc[-1] = perturbed_closes.iloc[-1] * 1.5
    m_pert = replay.deterministic_replay(spec, perturbed_closes, opens=prices.opens)
    assert m1.total_orders == m_pert.total_orders
    assert m1.sample_orders == m_pert.sample_orders


def test_graveyard_archives_and_matches_duplicate_spec(database: sa.engine.Engine) -> None:
    spec = {"signal": "sma", "window": 50, "universe": ["SPUS"]}
    with database.begin() as conn:
        entry = graveyard.bury_strategy(
            conn,
            GraveyardRecordRequest(
                strategy_name="bad-sma",
                hypothesis="Short SMA catches quick swings",
                spec=spec,
                metrics={"sharpe": -0.3},
                failure_reasons=["Negative OOS Sharpe after costs"],
                regime_context="ranging",
            ),
        )
        listed = graveyard.list_graveyard(conn)
        matched = graveyard.find_prior_failures(conn, dict(reversed(list(spec.items()))))
    assert len(listed) == 1
    assert listed[0].id == entry.id
    assert len(matched) == 1


def test_role_agents_enforce_least_privilege_and_never_place_orders(
    database: sa.engine.Engine,
) -> None:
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
                rationale="Passed",
            )
        )
        denied = roles.dispatch_agent(
            conn,
            RoleDispatchRequest(
                role="risk_supervisor",
                action="place_unrestricted_order",
                question="Buy SPUS now",
            ),
        )
        assert denied.permitted is False
        assert "unrestricted orders" in denied.reason

        wrong_role = roles.dispatch_agent(
            conn,
            RoleDispatchRequest(
                role="market_analyst",
                action="veto_execution",
                question="Stop trading",
            ),
        )
        assert wrong_role.permitted is False

        ok = roles.dispatch_agent(
            conn,
            RoleDispatchRequest(
                role="compliance_analyst",
                action="flag_compliance",
                question="Is SPUS Shariah compliant?",
                symbol="SPUS",
            ),
        )
        assert ok.permitted is True
        assert ok.answer is not None and "SPUS" in ok.answer


def test_counterfactual_evaluates_authorized_and_rejected_decisions(
    database: sa.engine.Engine,
) -> None:
    dates = pd.bdate_range("2026-06-01", periods=10)
    closes = pd.DataFrame({"SPUS": np.linspace(100.0, 110.0, 10)}, index=dates)
    with database.begin() as conn:
        conn.execute(
            sa.insert(decisions).values(
                id=uuid4(),
                as_of=date(2026, 6, 1),
                instrument="SPUS",
                strategy="s1",
                action="authorize",
                authorized=True,
                proposed_weight=0.20,
                payload={},
            )
        )
        conn.execute(
            sa.insert(decisions).values(
                id=uuid4(),
                as_of=date(2026, 6, 1),
                instrument="SPUS",
                strategy="s2",
                action="reject",
                authorized=False,
                proposed_weight=0.20,
                payload={},
            )
        )
        outcomes = counterfactual.analyze_counterfactuals(conn, closes, horizon_days=5)
    assert {o.verdict for o in outcomes} == {"helped", "missed_gain"}


def test_ecosystem_api_routes(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    prices = _prices(["SPUS", "HLAL", "UMMA", "SPSK"], n=420)
    monkeypatch.setattr(history, "cached_prices", lambda s, c, names: prices)
    monkeypatch.setattr(history, "cached_closes", lambda s, c, names: prices.closes)

    dna_resp = client.post(
        "/intelligence/dna",
        json={"strategies": ["halal-etf-trend", "halal-multi-trend"]},
    )
    assert dna_resp.status_code == 200
    assert len(dna_resp.json()["profiles"]) == 2

    cap_resp = client.post(
        "/intelligence/capacity",
        json={
            "gross_sharpe": 1.4,
            "annual_vol": 0.12,
            "annual_turnover": 6.0,
            "adv_notional": 2_000_000.0,
        },
    )
    assert cap_resp.status_code == 200
    assert cap_resp.json()["max_practical_aum_usd"] > 0.0

    mkt_resp = client.post(
        "/intelligence/marketplace",
        json={
            "total_capital_usd": 500_000.0,
            "proposals": [
                {
                    "strategy": "alpha1",
                    "expected_annual_return": 0.12,
                    "expected_annual_vol": 0.10,
                    "uncertainty": 0.20,
                    "liquidity_cap_usd": 500_000.0,
                    "requested_capital_usd": 300_000.0,
                }
            ],
        },
    )
    assert mkt_resp.status_code == 200
    assert mkt_resp.json()["allocated_usd"]["alpha1"] > 0.0

    cm_resp = client.post("/intelligence/cross-market", json={"symbols": ["SPUS", "SPSK"]})
    assert cm_resp.status_code == 200

    rep_resp = client.post("/intelligence/replay", json={"strategy_name": "halal-etf-trend"})
    assert rep_resp.status_code == 200
    assert len(rep_resp.json()["manifest_sha256"]) == 64

    gy_post = client.post(
        "/intelligence/graveyard",
        json={
            "strategy_name": "dead-rule",
            "hypothesis": "Test",
            "spec": {"k": 1},
            "failure_reasons": ["Overfit"],
        },
    )
    assert gy_post.status_code == 200
    assert len(client.get("/intelligence/graveyard").json()) == 1

    ag_resp = client.post(
        "/intelligence/agents/dispatch",
        json={
            "role": "research",
            "action": "place_unrestricted_order",
            "question": "Buy now",
        },
    )
    assert ag_resp.status_code == 200
    assert ag_resp.json()["permitted"] is False

    cmp_resp = client.post(
        "/compliance/compare",
        json={
            "symbol": "TEST",
            "as_of": "2026-06-30",
            "total_revenue": 1000.0,
            "impure_income": 10.0,
            "interest_bearing_debt": 310.0,  # fails AAOIFI 30%, passes DJIM/S&P/MSCI 33%
            "cash_and_interest_securities": 100.0,
            "accounts_receivable": 100.0,
            "denominator_value": 1000.0,
            "activities": [],
        },
    )
    assert cmp_resp.status_code == 200
    cmp_body = cmp_resp.json()
    assert cmp_body["unanimous_allowed"] is False
    assert cmp_body["verdicts"]["AAOIFI_21"]["allowed"] is False
    assert cmp_body["verdicts"]["DJIM"]["allowed"] is True

    rel_resp = client.get("/data-quality/reliability/SPUS")
    assert rel_resp.status_code == 200
    assert "score" in rel_resp.json()
