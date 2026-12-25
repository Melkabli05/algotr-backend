from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.quant import regime_engine


def _trending_series(n: int = 180, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    # Earlier mild swings followed by a steady calm uptrend so volatility state stays normal/low.
    rets = 0.002 + rng.normal(0.0, 0.006, size=n)
    tail = min(40, n)
    rets[-tail:] = 0.0025 + rng.normal(0.0, 0.003, size=tail)
    return pd.Series(100.0 * np.cumprod(1.0 + rets), index=dates)


def _volatile_series(n: int = 180, seed: int = 2) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    calm = rng.normal(0.0, 0.004, size=n - 40)
    stress = rng.normal(-0.001, 0.035, size=40)
    rets = np.concatenate([calm, stress])
    return pd.Series(100.0 * np.cumprod(1.0 + rets), index=dates)


def test_shannon_uncertainty_bounds() -> None:
    assert regime_engine.shannon_uncertainty({"a": 1.0, "b": 0.0, "c": 0.0}) == 0.0
    uniform = regime_engine.shannon_uncertainty({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3})
    assert abs(uniform - 1.0) < 1e-12


def test_trend_strength_positive_for_steady_uptrend_and_zero_for_flat() -> None:
    dates = pd.bdate_range("2024-01-01", periods=100)
    uptrend = pd.Series(100.0 * np.exp(np.linspace(0.0, 0.25, 100)), index=dates)
    flat = pd.Series(100.0, index=dates)
    assert regime_engine.trend_strength(uptrend, window=90) > 0.5
    assert regime_engine.trend_strength(flat, window=90) == 0.0


def test_detect_regime_returns_valid_snapshot_and_stressed_volatility() -> None:
    trend_snap = regime_engine.detect_regime(_trending_series(), min_hmm_obs=1000)
    assert trend_snap.dominant_regime == "trending"
    assert abs(sum(trend_snap.probabilities.values()) - 1.0) < 1e-12
    assert 0.0 <= trend_snap.uncertainty <= 1.0
    assert trend_snap.model_version == regime_engine.MODEL_VERSION

    vol_snap = regime_engine.detect_regime(_volatile_series(), min_hmm_obs=1000)
    assert vol_snap.volatility_state == "stressed"
    assert vol_snap.dominant_regime == "volatile"
    assert vol_snap.annual_volatility > trend_snap.annual_volatility


def test_detect_regime_is_strictly_causal_with_as_of() -> None:
    series = _trending_series(n=150, seed=10)
    cutoff: date = series.index[110].date()
    original = regime_engine.detect_regime(series, as_of=cutoff, min_hmm_obs=1000)

    shocked = series.copy()
    shocked.iloc[111:] = shocked.iloc[111:] * 5.0
    after_shock = regime_engine.detect_regime(shocked, as_of=cutoff, min_hmm_obs=1000)
    assert original == after_shock


def test_detect_regime_short_series_fallback_and_empty_error() -> None:
    short = _trending_series(n=15, seed=3)
    snap = regime_engine.detect_regime(short)
    assert abs(sum(snap.probabilities.values()) - 1.0) < 1e-12
    assert 0.0 <= snap.uncertainty <= 1.0

    with pytest.raises(ValueError, match="empty"):
        regime_engine.detect_regime(pd.Series(dtype=float))


def test_detect_regime_runs_real_hmm_when_enough_history() -> None:
    snap = regime_engine.detect_regime(_volatile_series(n=200, seed=4), min_hmm_obs=120)
    assert abs(sum(snap.probabilities.values()) - 1.0) < 1e-12
    assert snap.dominant_regime in {"trending", "ranging", "volatile"}
    assert 0.0 <= snap.uncertainty <= 1.0


def test_expanding_regimes_are_chronological() -> None:
    series = _trending_series(n=160, seed=8)
    snaps = regime_engine.expanding_regimes(series, min_obs=100, step=20)
    assert len(snaps) == 4
    dates = [snap.as_of for snap in snaps]
    assert dates == sorted(dates)
    assert len(set(dates)) == len(dates)
