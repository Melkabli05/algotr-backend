import numpy as np
import pandas as pd
import pytest

from app.quant import attribution


def test_asset_attribution_is_strictly_lagged() -> None:
    dates = pd.bdate_range("2024-01-01", periods=5)
    weights = pd.DataFrame({"A": [0.5, 0.5, 1.0, 0.0, 0.0], "B": [0.5, 0.5, 0.0, 1.0, 1.0]}, dates)
    returns = pd.DataFrame(
        {"A": [0.01, 0.02, 0.03, 0.04, 0.05], "B": [-0.01, 0.0, 0.01, 0.02, 0.03]}, index=dates
    )
    contrib = attribution.asset_attribution(weights, returns)
    # A earns: 0*0.01 + 0.5*0.02 + 0.5*0.03 + 1.0*0.04 + 0*0.05 = 0.065
    assert contrib["A"] == pytest.approx(0.065)

    mutated = weights.copy()
    mutated.iloc[-1] = [1.0, 0.0]
    assert attribution.asset_attribution(mutated, returns).equals(contrib)


def test_benchmark_attribution_recovers_beta_alpha_and_capture() -> None:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-01", periods=252)
    bench = pd.Series(rng.normal(0.0004, 0.01, size=252), index=dates)
    strat = 0.0005 + 0.5 * bench
    found = attribution.benchmark_attribution(strat, bench, periods_per_year=252)
    assert found.observations == 252
    assert found.beta == pytest.approx(0.5, abs=1e-9)
    assert found.alpha_annual == pytest.approx(0.0005 * 252, abs=1e-9)
    assert found.r_squared == pytest.approx(1.0, abs=1e-9)
    assert found.up_capture > 0.5
    assert found.down_capture < 0.5


def test_regime_attribution_separates_regimes_and_sums_shares() -> None:
    dates = pd.bdate_range("2024-01-01", periods=40)
    rets = pd.Series([0.005] * 20 + [-0.005] * 20, index=dates)
    regimes = pd.Series(["trending"] * 20 + ["volatile"] * 20, index=dates)
    rows = attribution.regime_attribution(rets, regimes)
    assert len(rows) == 2
    assert sum(row.share for row in rows) == pytest.approx(1.0)
    by_name = {row.regime: row for row in rows}
    assert by_name["trending"].mean_daily > 0.0
    assert by_name["volatile"].mean_daily < 0.0


def test_stress_test_increases_vol_under_correlation_breakdown() -> None:
    rng = np.random.default_rng(15)
    dates = pd.bdate_range("2024-01-01", periods=250)
    asset_returns = pd.DataFrame(
        {
            "A": rng.normal(0.0, 0.01, size=250),
            "B": rng.normal(0.0, 0.01, size=250),
            "C": rng.normal(0.0, 0.01, size=250),
        },
        index=dates,
    )
    weights = {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}
    report = attribution.stress_test(weights, asset_returns, correlation_shock=0.90)
    assert report.stressed_annual_vol > report.base_annual_vol
    assert report.stressed_var_99_1d > 0.0
    assert len(report.scenarios) == 2
    assert report.scenarios[0].portfolio_return == pytest.approx(-0.20)
