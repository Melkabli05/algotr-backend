import numpy as np
import pandas as pd

from app.quant import allocation, risk, validation


def test_ewma_volatility_is_causal_and_positive() -> None:
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(0.0, 0.01, 100))
    vol = risk.ewma_volatility(returns)
    assert len(vol) == len(returns)
    assert (vol > 0).all()
    # Changing the last return must not alter earlier volatility estimates.
    shocked = returns.copy()
    shocked.iloc[-1] = 0.50
    vol_shocked = risk.ewma_volatility(shocked)
    assert np.allclose(vol.iloc[:-1].to_numpy(), vol_shocked.iloc[:-1].to_numpy())
    assert vol_shocked.iloc[-1] == vol.iloc[-1]


def test_fhs_var_exceeds_zero_and_cvar_at_least_var() -> None:
    rng = np.random.default_rng(123)
    returns = pd.Series(rng.standard_t(df=4, size=250) * 0.01)
    result = risk.fhs_value_at_risk(returns, confidence=0.95, horizon=1)
    assert result["volatility"] > 0.0
    assert result["historical"] > 0.0
    assert result["shortfall"] >= result["historical"]


def test_kupiec_pof_test_accepts_calibrated_and_rejects_broken() -> None:
    assert risk.kupiec_pof_test(violations=12, total=250, confidence=0.95) > 0.5
    assert risk.kupiec_pof_test(violations=40, total=250, confidence=0.95) < 0.001


def test_shrink_covariance_and_hrp_properties() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(0.0, 0.01, 300)
    frame = pd.DataFrame(
        {
            "A": base,
            "B": base + rng.normal(0.0, 0.001, 300),
            "C": rng.normal(0.0, 0.01, 300),
            "D": rng.normal(0.0, 0.01, 300),
        }
    )
    shrunk = allocation.shrink_covariance(frame, intensity=0.2)
    assert np.allclose(shrunk, shrunk.T)
    weights = allocation.hierarchical_risk_parity(shrunk)
    assert weights.shape == (4,)
    assert (weights >= 0).all()
    assert abs(float(weights.sum()) - 1.0) < 1e-12
    # Independent assets C and D should each receive more weight than correlated twins A and B.
    assert weights[2] > weights[0]
    assert weights[3] > weights[1]


def test_studentized_sharpe_difference_p_is_monotone_and_bounded() -> None:
    rng = np.random.default_rng(99)
    bench = pd.Series(rng.normal(0.0002, 0.01, 300))
    better = bench + 0.003
    worse = bench - 0.003
    p_better = validation.sharpe_difference_p(better, bench, reps=300)
    p_worse = validation.sharpe_difference_p(worse, bench, reps=300)
    assert 0.0 < p_better < 0.05
    assert p_worse > 0.90


def test_cscv_pbo_supports_embargo() -> None:
    rng = np.random.default_rng(11)
    candidates = pd.DataFrame(rng.normal(0.0, 0.01, (200, 4)), columns=list("ABCD"))
    pbo = validation.probability_of_overfitting(candidates, partitions=8, embargo=3)
    assert 0.0 <= pbo <= 1.0
