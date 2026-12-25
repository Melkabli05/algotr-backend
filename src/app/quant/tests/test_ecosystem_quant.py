from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from app.core import data_quality
from app.quant import capacity, cross_market, dna, events, marketplace, scenarios, uncertainty


def test_data_reliability_score_penalizes_bad_data_and_blocks_trading() -> None:
    dates = pd.bdate_range("2025-01-01", periods=80)
    clean = pd.Series(100.0 * np.cumprod(1.0 + np.linspace(-0.001, 0.002, 80)), index=dates)
    now = datetime(dates[-1].year, dates[-1].month, dates[-1].day, 23, 59, tzinfo=UTC)
    good = data_quality.reliability_score(clean, "SPUS", now)
    assert good.score == 100.0
    assert good.tradable is True

    # Duplicate timestamps + negative price + stale timestamp -> non-tradable.
    bad_idx = dates.append(pd.DatetimeIndex([dates[-1]]))
    bad_vals = np.append(clean.to_numpy(), -5.0)
    bad = pd.Series(bad_vals, index=bad_idx)
    stale_now = now + timedelta(days=5)
    report = data_quality.reliability_score(bad, "SPUS", stale_now)
    assert report.duplicate_timestamps == 1
    assert report.stale_sessions >= 1
    assert report.score < 70.0
    assert report.tradable is False


def test_strategy_dna_and_clone_detection() -> None:
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2024-01-01", periods=250)
    base = rng.normal(0.0006, 0.01, size=250)
    clone = base + rng.normal(0.0, 0.0005, size=250)
    orth = rng.normal(0.0003, 0.01, size=250)
    df = pd.DataFrame({"S1": base, "S2": clone, "S3": orth}, index=dates)
    regimes = pd.Series(["trending" if i % 2 == 0 else "ranging" for i in range(250)], index=dates)
    dnas = {name: dna.extract_dna(name, df[name], regimes=regimes) for name in df.columns}

    pairs = dna.detect_clones(df, dnas=dnas, clone_threshold=0.80)
    assert pairs[0].strategy_a == "S1" and pairs[0].strategy_b == "S2"
    assert pairs[0].is_clone is True
    assert pairs[-1].is_clone is False


def test_capacity_curve_monotonically_decays_with_aum() -> None:
    rep = capacity.estimate_capacity(
        gross_sharpe=1.5,
        annual_vol=0.12,
        annual_turnover=12.0,
        adv_notional=1_000_000.0,
    )
    sharpes = [pt.net_sharpe for pt in rep.curve]
    assert sharpes == sorted(sharpes, reverse=True)
    assert rep.max_practical_aum_usd > 0.0


def test_capital_marketplace_discounts_uncertainty_and_rejects_weak_proposals() -> None:
    props = [
        marketplace.CapitalProposal(
            strategy="strong",
            expected_annual_return=0.14,
            expected_annual_vol=0.10,
            uncertainty=0.15,
            liquidity_cap_usd=500_000.0,
            requested_capital_usd=400_000.0,
        ),
        marketplace.CapitalProposal(
            strategy="uncertain",
            expected_annual_return=0.20,
            expected_annual_vol=0.10,
            uncertainty=0.90,
            liquidity_cap_usd=500_000.0,
            requested_capital_usd=400_000.0,
        ),
        marketplace.CapitalProposal(
            strategy="low_sharpe",
            expected_annual_return=0.01,
            expected_annual_vol=0.20,
            uncertainty=0.20,
            liquidity_cap_usd=500_000.0,
            requested_capital_usd=400_000.0,
        ),
    ]
    alloc = marketplace.allocate_marketplace(props, total_capital_usd=1_000_000.0)
    assert alloc.allocated_usd["strong"] == pytest.approx(400_000.0)
    assert alloc.allocated_usd["uncertain"] == 0.0
    assert alloc.allocated_usd["low_sharpe"] == 0.0
    assert "uncertain" in alloc.rejected
    assert "low_sharpe" in alloc.rejected
    assert alloc.cash_reserve_usd == pytest.approx(600_000.0)

    dup = marketplace.CapitalProposal(
        strategy="dup",
        expected_annual_return=0.10,
        expected_annual_vol=0.10,
        uncertainty=0.20,
        liquidity_cap_usd=500_000.0,
        requested_capital_usd=100_000.0,
    )
    with pytest.raises(ValueError, match="Duplicate strategy names"):
        marketplace.allocate_marketplace([dup, dup], total_capital_usd=500_000.0)


def test_event_study_detects_systematic_abnormal_reaction() -> None:
    rng = np.random.default_rng(12)
    dates = pd.bdate_range("2023-01-01", periods=500)
    bench = pd.Series(rng.normal(0.0003, 0.01, size=500), index=dates)
    asset = bench.copy() + rng.normal(0.0, 0.002, size=500)
    evt_dates = [dates[idx].date() for idx in (100, 180, 260, 340, 420)]
    for idx in (100, 180, 260, 340, 420):
        asset.iloc[idx] += 0.05  # strong positive jump on event day
    res = events.event_study(
        asset, bench, evt_dates, estimation_window=60, pre_window=1, post_window=3
    )
    assert res.event_count == 5
    assert res.mean_car > 0.03
    assert res.predictive is True


def test_cross_market_detects_correlation_stress_and_risk_regime() -> None:
    rng = np.random.default_rng(9)
    n = 100
    dates = pd.bdate_range("2025-01-01", periods=n)
    common = rng.normal(0.001, 0.01, size=n)
    closes = pd.DataFrame(
        {
            "SPUS": 100.0 * np.cumprod(1.0 + common + 0.003),
            "HLAL": 100.0 * np.cumprod(1.0 + common + 0.0025),
            "SPSK": 100.0 * np.cumprod(1.0 + common * 0.9 - 0.001),
        },
        index=dates,
    )
    snap = cross_market.analyze_cross_market(closes)
    assert snap.correlation_stress is True
    assert snap.risk_regime == "risk_on"
    assert len(snap.pairs) == 3


def test_ood_detector_and_uncertainty_assessment() -> None:
    rng = np.random.default_rng(21)
    train = rng.normal(0.0, 1.0, size=(200, 3))
    det = uncertainty.OodDetector().fit(train)
    d_in = det.distance([0.1, -0.1, 0.2])
    d_out = det.distance([8.0, -7.0, 9.0])
    assert d_out > d_in * 5.0

    ok = uncertainty.assess_uncertainty([0.05, 0.051, 0.049], ood_distance=d_in, feature_dim=3)
    bad = uncertainty.assess_uncertainty([0.01, 0.15, -0.10], ood_distance=d_out, feature_dim=3)
    assert ok.reliable is True
    assert bad.reliable is False
    assert bad.combined_uncertainty > ok.combined_uncertainty


def test_operational_stress_and_cash_flow_projection() -> None:
    rng = np.random.default_rng(4)
    rets = pd.DataFrame({"SPUS": rng.normal(0.0, 0.015, 100)})
    ops = scenarios.operational_stress({"SPUS": 0.8}, rets, spread_bps=10.0, delay_days=3)
    assert len(ops) == 2
    assert ops[0].portfolio_return is not None and ops[0].portfolio_return < 0.0
    assert ops[1].portfolio_return is not None and ops[1].portfolio_return <= 0.0

    plan = scenarios.project_cash_flows(
        100_000.0,
        0.08,
        0.12,
        monthly_contribution=1_000.0,
        reserve_ratio=0.10,
        months=24,
        paths=500,
    )
    assert plan.required_reserve_usd == pytest.approx(10_000.0)
    assert plan.investable_capital_usd == pytest.approx(90_000.0)
    assert plan.p10_terminal <= plan.median_terminal <= plan.p90_terminal


def test_marketplace_uses_pairwise_correlation_and_requires_complete_matrix() -> None:
    proposals = [
        marketplace.CapitalProposal(
            strategy=name,
            expected_annual_return=0.15,
            expected_annual_vol=0.10,
            uncertainty=0.10,
            liquidity_cap_usd=1_000_000.0,
            requested_capital_usd=1_000_000.0,
        )
        for name in ("trend_a", "trend_b", "diversifier")
    ]
    independent = {
        "trend_a": {"trend_b": 0.0, "diversifier": 0.0},
        "trend_b": {"trend_a": 0.0, "diversifier": 0.0},
        "diversifier": {"trend_a": 0.0, "trend_b": 0.0},
    }
    correlated = {
        "trend_a": {"trend_b": 0.95, "diversifier": 0.0},
        "trend_b": {"trend_a": 0.95, "diversifier": 0.0},
        "diversifier": {"trend_a": 0.0, "trend_b": 0.0},
    }
    base = marketplace.allocate_marketplace(proposals, 1_000_000.0, correlations=independent)
    adjusted = marketplace.allocate_marketplace(proposals, 1_000_000.0, correlations=correlated)
    assert adjusted.allocation_method == "pairwise_correlation_adjusted_heuristic"
    assert adjusted.scores["diversifier"] > adjusted.scores["trend_a"]
    assert base.allocation_method == "pairwise_correlation_adjusted_heuristic"
    with pytest.raises(ValueError, match="complete, symmetric"):
        marketplace.allocate_marketplace(proposals, 1_000_000.0, correlations={"trend_a": {}})
