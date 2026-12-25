import numpy as np
import pandas as pd
import pytest

from app.quant import scenarios


def _returns_frame(n: int = 200, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame(
        {
            "SPUS": rng.normal(0.0005, 0.01, size=n),
            "HLAL": rng.normal(0.0004, 0.012, size=n),
            "SPSK": rng.normal(0.0001, 0.004, size=n),
        },
        index=dates,
    )


def test_simulate_distribution_is_deterministic_and_coherent() -> None:
    rets = _returns_frame()["SPUS"]
    d1 = scenarios.simulate_distribution(rets, horizon_days=21, paths=1000, loss_limit=0.05, seed=7)
    d2 = scenarios.simulate_distribution(rets, horizon_days=21, paths=1000, loss_limit=0.05, seed=7)
    assert d1 == d2
    assert d1.paths == 1000
    assert 0.0 <= d1.prob_positive <= 1.0
    assert d1.p05 <= d1.p25 <= d1.median_return <= d1.p75 <= d1.p95
    assert d1.expected_shortfall_95 >= d1.var_95
    assert d1.expected_shortfall_99 >= d1.var_99
    assert d1.prob_breach_limit is not None
    assert 0.0 <= d1.prob_breach_limit <= 1.0


def test_simulate_distribution_handles_short_history_and_bad_args() -> None:
    short = pd.Series([0.01] * 10)
    dist = scenarios.simulate_distribution(short, horizon_days=5, paths=100, loss_limit=0.05)
    assert dist.paths == 0
    assert dist.prob_positive == 0.0
    assert dist.prob_breach_limit == 0.0

    with pytest.raises(ValueError, match="horizon_days"):
        scenarios.simulate_distribution(short, horizon_days=0)
    with pytest.raises(ValueError, match="paths"):
        scenarios.simulate_distribution(short, paths=0)


def test_factor_dominance_distinguishes_correlated_vs_orthogonal() -> None:
    rng = np.random.default_rng(99)
    n = 300
    dates = pd.bdate_range("2024-01-01", periods=n)
    base = rng.normal(0.0, 0.01, size=n)
    twins = pd.DataFrame(
        {"A": base, "B": base + rng.normal(0.0, 1e-4, size=n)},
        index=dates,
    )
    shares_t, eff_t = scenarios.factor_dominance(twins)
    assert abs(sum(shares_t) - 1.0) < 1e-9
    assert eff_t < 1.05

    orth = pd.DataFrame(
        {"A": rng.normal(0.0, 0.01, size=n), "B": rng.normal(0.0, 0.01, size=n)},
        index=dates,
    )
    shares_o, eff_o = scenarios.factor_dominance(orth)
    assert abs(sum(shares_o) - 1.0) < 1e-9
    assert eff_o > 1.85


def test_digital_twin_produces_five_what_ifs_and_look_through_breaches() -> None:
    rets = _returns_frame()
    weights = {"SPUS": 0.5, "HLAL": 0.3, "SPSK": 0.2}
    report = scenarios.digital_twin(
        weights,
        rets,
        etf_holdings={
            "SPUS": {"AAPL": 0.40, "MSFT": 0.60},
            "HLAL": {"AAPL": 0.50, "NVDA": 0.50},
        },
        sector_of=lambda sym: "Tech" if sym in {"AAPL", "MSFT", "NVDA"} else "Sukuk",
        max_single_name=0.15,
        max_sector=0.40,
        paths=500,
        seed=11,
    )
    assert len(report.what_ifs) == 5
    names = {item.name for item in report.what_ifs}
    assert names == {
        "volatility_2x",
        "correlation_convergence_0.95",
        "largest_position_gap_-20pct",
        "largest_position_gap_-35pct",
        "broad_market_crash_-20pct",
    }
    vol2x = next(item for item in report.what_ifs if item.name == "volatility_2x")
    assert vol2x.annual_vol == pytest.approx(2.0 * report.base_annual_vol)
    corr = next(item for item in report.what_ifs if item.name == "correlation_convergence_0.95")
    assert corr.annual_vol is not None and corr.annual_vol >= report.base_annual_vol
    assert "AAPL" in report.single_name_breaches
    assert "Tech" in report.sector_breaches
    assert 1.0 <= report.effective_num_factors <= 3.0


def test_marginal_portfolio_impact_reflects_delta_risk_and_exposure() -> None:
    rets = _returns_frame()
    impact = scenarios.marginal_portfolio_impact(
        {"SPSK": 0.2},
        "SPUS",
        0.5,
        rets,
        max_single_name=0.15,
    )
    assert impact.instrument == "SPUS"
    assert impact.current_weight == pytest.approx(0.0)
    assert impact.proposed_weight == pytest.approx(0.5)
    assert impact.delta_weight == pytest.approx(0.5)
    assert impact.gross_before == pytest.approx(0.2)
    assert impact.gross_after == pytest.approx(0.7)
    assert impact.vol_after > impact.vol_before
    assert impact.delta_vol > 0.0
    assert "SPUS" in impact.single_name_breaches
