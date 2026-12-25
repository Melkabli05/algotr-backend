import numpy as np
import pandas as pd

from app.quant import alpha


def _synthetic_panel(
    n_days: int = 80,
    n_assets: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    cols = [f"S{i}" for i in range(n_assets)]
    returns = rng.normal(0.0005, 0.015, size=(n_days, n_assets))
    closes = pd.DataFrame(100.0 * np.cumprod(1.0 + returns, axis=0), index=dates, columns=cols)
    fwd_1 = alpha.forward_returns(closes, 1)
    return closes, fwd_1


def test_perfect_positive_and_negative_signals_give_unit_rank_ic() -> None:
    closes, fwd_1 = _synthetic_panel()
    pos_ic = alpha.rank_ic(fwd_1, fwd_1, min_assets=5)
    pos_summary = alpha.ic_summary(pos_ic)
    assert pos_summary.observations > 50
    assert abs(pos_summary.mean_ic - 1.0) < 1e-12
    assert pos_summary.hit_rate == 1.0

    neg_ic = alpha.rank_ic(-fwd_1, fwd_1, min_assets=5)
    neg_summary = alpha.ic_summary(neg_ic)
    assert abs(neg_summary.mean_ic + 1.0) < 1e-12
    assert neg_summary.hit_rate == 0.0

    q_pos = alpha.quantile_spread(fwd_1, closes, horizon=1, quantiles=5)
    assert q_pos.spread > 0.0
    assert q_pos.top_mean > q_pos.bottom_mean
    assert 0.0 <= q_pos.top_turnover <= 1.0


def test_noise_signal_has_near_zero_ic_and_small_t_stat() -> None:
    closes, fwd_1 = _synthetic_panel(n_days=200, n_assets=15, seed=7)
    rng = np.random.default_rng(99)
    noise = pd.DataFrame(
        rng.normal(0.0, 1.0, size=closes.shape),
        index=closes.index,
        columns=closes.columns,
    )
    summary = alpha.ic_summary(alpha.rank_ic(noise, fwd_1, min_assets=5))
    assert abs(summary.mean_ic) < 0.08
    assert abs(summary.t_stat) < 3.0


def test_signal_decay_tracks_horizon_structure() -> None:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-01", periods=100)
    cols = [f"A{i}" for i in range(10)]
    drift = np.linspace(-0.004, 0.004, len(cols))
    returns = drift[None, :] + rng.normal(0.0, 0.005, size=(len(dates), len(cols)))
    closes = pd.DataFrame(100.0 * np.cumprod(1.0 + returns, axis=0), index=dates, columns=cols)
    signal = pd.DataFrame(
        np.tile(drift, (len(dates), 1)),
        index=dates,
        columns=cols,
    )
    decay = alpha.signal_decay(signal, closes, horizons=(1, 5, 21), min_assets=5)
    assert set(decay.keys()) == {1, 5, 21}
    assert decay[21].mean_ic > decay[1].mean_ic > 0.2


def test_regime_ic_separates_predictive_and_inverted_regimes() -> None:
    closes, fwd_1 = _synthetic_panel(n_days=60, n_assets=10, seed=5)
    half = len(closes) // 2
    signal = fwd_1.copy()
    signal.iloc[half:] = -fwd_1.iloc[half:]
    labels = pd.Series(
        ["trending"] * half + ["ranging"] * (len(closes) - half),
        index=closes.index,
    )
    by_regime = alpha.regime_ic(signal, closes, labels, horizon=1, min_assets=5)
    assert by_regime["trending"].mean_ic > 0.99
    assert by_regime["ranging"].mean_ic < -0.99


def test_factor_correlation_detects_collinear_twins_vs_orthogonal() -> None:
    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2024-01-01", periods=60)
    cols = [f"T{i}" for i in range(12)]
    base = pd.DataFrame(rng.normal(size=(60, 12)), index=dates, columns=cols)
    twin = base + rng.normal(0.0, 0.05, size=(60, 12))
    indep = pd.DataFrame(rng.normal(size=(60, 12)), index=dates, columns=cols)
    corr = alpha.factor_correlation({"base": base, "twin": twin, "indep": indep}, min_assets=5)
    assert corr.loc["base", "base"] == 1.0
    assert corr.loc["base", "twin"] > 0.95
    assert abs(float(corr.loc["base", "indep"])) < 0.15


def test_orthogonalize_removes_existing_exposure_and_is_causal() -> None:
    rng = np.random.default_rng(33)
    dates = pd.bdate_range("2024-01-01", periods=40)
    cols = [f"X{i}" for i in range(12)]
    existing = pd.DataFrame(rng.normal(size=(40, 12)), index=dates, columns=cols)
    pure_alpha = pd.DataFrame(rng.normal(size=(40, 12)), index=dates, columns=cols)
    candidate = 2.0 * existing + pure_alpha

    resid = alpha.orthogonalize(candidate, {"existing": existing}, min_assets=5)
    for dt in dates:
        r = resid.loc[dt].to_numpy(dtype=float)
        e = existing.loc[dt].to_numpy(dtype=float)
        assert abs(float(np.corrcoef(r, e)[0, 1])) < 1e-6

    shocked = candidate.copy()
    shocked.iloc[-1] = 999.0
    resid_shocked = alpha.orthogonalize(shocked, {"existing": existing}, min_assets=5)
    assert np.allclose(resid.iloc[:-1].to_numpy(), resid_shocked.iloc[:-1].to_numpy())


def test_evaluate_signal_returns_complete_alpha_report() -> None:
    closes, fwd_1 = _synthetic_panel(n_days=60, n_assets=10, seed=19)
    rng = np.random.default_rng(29)
    existing = pd.DataFrame(
        rng.normal(size=closes.shape),
        index=closes.index,
        columns=closes.columns,
    )
    candidate = existing + fwd_1 * 50.0
    labels = pd.Series("trending", index=closes.index)
    report = alpha.evaluate_signal(
        "test_sig",
        candidate,
        closes,
        horizons=(1, 5),
        primary_horizon=1,
        quantiles=5,
        regimes=labels,
        existing={"existing": existing},
        min_assets=5,
    )
    assert report.name == "test_sig"
    assert set(report.decay.keys()) == {1, 5}
    assert report.quantiles.spread > 0.0
    assert "trending" in report.by_regime
    assert report.incremental_ic is not None
    assert report.incremental_ic.mean_ic > 0.3


def test_ic_t_statistic_is_reduced_for_serially_dependent_ic() -> None:
    rng = np.random.default_rng(2026)
    innovations = rng.normal(0.0, 0.01, size=500)
    iid = pd.Series(0.002 + innovations)
    ar = np.zeros_like(innovations)
    for index in range(1, len(ar)):
        ar[index] = 0.9 * ar[index - 1] + innovations[index]
    dependent = pd.Series(0.002 + ar)
    iid_summary = alpha.ic_summary(iid)
    dependent_summary = alpha.ic_summary(dependent)
    assert abs(dependent_summary.t_stat) < abs(iid_summary.t_stat)
