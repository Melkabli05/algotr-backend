import numpy as np
import pandas as pd
import pytest

from app.quant import conformal, tail_risk, validation


def test_evt_pot_tail_fits_fat_tails_and_orders_quantiles() -> None:
    rng = np.random.default_rng(123)
    returns = pd.Series(rng.standard_t(df=4, size=800) * 0.01, name="SPUS")
    est = tail_risk.evt_pot_tail(returns, threshold_quantile=0.90)
    assert est.total_observations == 800
    assert est.exceedances >= 15
    assert est.var_995 >= est.var_99 > 0.0
    assert np.isfinite(est.shape_xi)
    if est.expected_shortfall_valid:
        assert est.expected_shortfall_99 is not None
        assert est.expected_shortfall_995 is not None
        assert est.expected_shortfall_99 >= est.var_99
        assert est.expected_shortfall_995 >= est.var_995
    else:
        assert est.expected_shortfall_99 is None
        assert est.expected_shortfall_995 is None


def test_evt_pot_tail_handles_short_history_and_bad_quantile() -> None:
    short = pd.Series([-0.02, -0.01, 0.0, 0.01, 0.02])
    est = tail_risk.evt_pot_tail(short, threshold_quantile=0.90)
    assert est.total_observations == 5
    assert est.exceedances < 15
    assert est.shape_xi == 0.0
    assert est.tail_index is None

    with pytest.raises(ValueError, match="threshold_quantile"):
        tail_risk.evt_pot_tail(short, threshold_quantile=0.995)


def test_tail_dependence_distinguishes_joint_crash_from_independent() -> None:
    rng = np.random.default_rng(7)
    n = 500
    base = rng.standard_t(df=4, size=n) * 0.01
    correlated = base + rng.normal(0.0, 0.002, size=n)
    independent = rng.standard_t(df=4, size=n) * 0.01

    dep_high = tail_risk.tail_dependence(
        pd.Series(base, name="A"), pd.Series(correlated, name="B"), quantile=0.05
    )
    dep_low = tail_risk.tail_dependence(
        pd.Series(base, name="A"), pd.Series(independent, name="C"), quantile=0.05
    )
    assert dep_high.linear_corr > 0.90
    assert dep_high.empirical_lower_tail > dep_low.empirical_lower_tail
    assert dep_high.student_t_lower_tail > dep_low.student_t_lower_tail
    assert 2.1 <= dep_high.student_t_df <= 60.0

    # Short series returns safe zeroed result.
    tiny = tail_risk.tail_dependence(pd.Series([0.01] * 5), pd.Series([0.02] * 5))
    assert tiny.observations == 5
    assert tiny.student_t_lower_tail == 0.0

    # Constant zero-variance series must not emit spurious tail dependence.
    const_dep = tail_risk.tail_dependence(pd.Series([0.0] * 100), pd.Series([0.0] * 100))
    assert const_dep.empirical_lower_tail == 0.0
    assert const_dep.student_t_lower_tail == 0.0
    assert const_dep.student_t_df == 0.0


def test_split_conformal_regressor_achieves_target_coverage() -> None:
    rng = np.random.default_rng(42)
    y_cal = rng.normal(0.0, 1.0, size=200)
    y_cal_pred = np.zeros(200)
    y_test = rng.normal(0.0, 1.0, size=200)
    y_test_pred = np.zeros(200)

    model = conformal.SplitConformalRegressor().calibrate(y_cal, y_cal_pred)
    intervals = model.predict_interval(y_test_pred, alpha=0.10)
    coverage = conformal.SplitConformalRegressor.empirical_coverage(y_test, intervals)
    assert len(intervals) == 200
    assert coverage >= 0.82
    assert all(iv.lower < iv.point_forecast < iv.upper for iv in intervals)

    with pytest.raises(RuntimeError, match="must be calibrated"):
        conformal.SplitConformalRegressor().predict_interval([0.0])


def test_estimate_execution_cost_scales_with_sqrt_participation() -> None:
    small = conformal.estimate_execution_cost(10_000.0, 1_000_000.0, 0.02, spread_bps=4.0)
    large = conformal.estimate_execution_cost(40_000.0, 1_000_000.0, 0.02, spread_bps=4.0)
    # 4x notional -> 2x market impact bps.
    assert large.market_impact_bps == pytest.approx(2.0 * small.market_impact_bps)
    assert small.spread_bps == pytest.approx(2.0)
    assert small.total_cost_usd == pytest.approx(10_000.0 * small.total_cost_bps / 10_000.0)

    with pytest.raises(ValueError, match="adv_notional"):
        conformal.estimate_execution_cost(1000.0, 0.0, 0.01)


def test_purged_walk_forward_splits_enforce_purge_and_embargo() -> None:
    folds = validation.purged_walk_forward_splits(100, n_splits=4, test_size=15, purge=3, embargo=2)
    assert len(folds) == 4
    for fold in folds:
        assert fold.train_indices
        assert fold.test_indices
        assert max(fold.train_indices) <= min(fold.test_indices) - 1 - 3
        assert fold.purged_count == 3
    # Confirm embargo gap between consecutive test windows.
    for prev, nxt in zip(folds, folds[1:], strict=False):
        assert min(nxt.test_indices) == max(prev.test_indices) + 1 + 2
        assert prev.embargoed_count == 2
    assert folds[-1].embargoed_count == 0


def test_adaptive_time_series_conformal_requires_observed_residuals_and_rolls() -> None:
    model = conformal.AdaptiveTimeSeriesConformal(max_window=50, min_observations=10)
    with pytest.raises(RuntimeError, match="Need 10 observed residuals"):
        model.predict_interval(0.0)
    for i in range(60):
        model.update(float(i) + 0.5, float(i))
    interval = model.predict_interval(10.0, alpha=0.10)
    assert interval.calibration_size == 50
    assert interval.radius == pytest.approx(0.5)
    assert interval.lower == pytest.approx(9.5)
    assert interval.upper == pytest.approx(10.5)


def test_effective_sample_size_penalizes_positive_serial_dependence() -> None:
    rng = np.random.default_rng(2026)
    innovations = rng.normal(0.0, 1.0, size=2_000)
    iid = pd.Series(innovations)
    ar = np.zeros_like(innovations)
    for index in range(1, len(ar)):
        ar[index] = 0.85 * ar[index - 1] + innovations[index]
    dependent = pd.Series(ar)
    assert validation.effective_sample_size(dependent) < validation.effective_sample_size(iid)
    assert abs(validation.sharpe_t_statistic(dependent)) < abs(
        dependent.mean() / dependent.std(ddof=1) * np.sqrt(len(dependent))
    )
