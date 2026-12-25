import numpy as np
import pandas as pd
import pytest

from app.features.systematic import ensemble


def test_bayesian_model_averaging_shrinks_and_sums_to_one() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-01", periods=300)
    strong = rng.normal(0.002, 0.01, size=300)
    weak = rng.normal(-0.001, 0.01, size=300)
    df = pd.DataFrame({"STRONG": strong, "WEAK": weak}, index=dates)

    weights = ensemble.bayesian_model_averaging(df)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["STRONG"] > weights["WEAK"]

    # Very short history shrinks heavily toward equal weighting (stronger prior dominance).
    short_w = ensemble.bayesian_model_averaging(df.iloc[:10], prior_precision=5.0)
    assert abs(short_w["STRONG"] - 0.5) < abs(weights["STRONG"] - 0.5)

    # Empty returns empty dict.
    assert ensemble.bayesian_model_averaging(pd.DataFrame()) == {}


def test_thompson_allocate_is_deterministic_and_favors_winner() -> None:
    rewards = [[0.9, 0.85, 0.88, 0.92, 0.87], [0.1, 0.15, 0.2, 0.12, 0.18]]
    w1 = ensemble.thompson_allocate(rewards, floor=0.1, seed=11)
    w2 = ensemble.thompson_allocate(rewards, floor=0.1, seed=11)
    assert w1 == w2
    assert sum(w1) == pytest.approx(1.0)
    assert w1[0] > 0.80
    assert w1[1] >= 0.10

    # Empty arm yields equal allocation.
    assert ensemble.thompson_allocate([[0.9], []]) == [0.5, 0.5]


def test_regime_aware_select_conditions_and_falls_back() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=200)
    regimes = pd.Series(["trending"] * 100 + ["ranging"] * 100, index=dates)
    trend_strat = np.concatenate([rng.normal(0.003, 0.01, 100), rng.normal(-0.002, 0.01, 100)])
    range_strat = np.concatenate([rng.normal(-0.002, 0.01, 100), rng.normal(0.003, 0.01, 100)])
    df = pd.DataFrame({"TREND": trend_strat, "RANGE": range_strat}, index=dates)

    w_trend, obs_t = ensemble.regime_aware_select(df, regimes, "trending", method="bma")
    w_range, obs_r = ensemble.regime_aware_select(df, regimes, "ranging", method="bma")
    assert obs_t == 100 and obs_r == 100
    assert w_trend["TREND"] > w_trend["RANGE"]
    assert w_range["RANGE"] > w_range["TREND"]

    # Thompson method also prefers matching regime specialist.
    wt_trend, _ = ensemble.regime_aware_select(df, regimes, "trending", method="thompson", seed=5)
    assert sum(wt_trend.values()) == pytest.approx(1.0)
    assert wt_trend["TREND"] > wt_trend["RANGE"]

    # Rare regime falls back cleanly to full sample.
    _, obs_fb = ensemble.regime_aware_select(df, regimes, "volatile", min_regime_obs=20)
    assert obs_fb == 200
