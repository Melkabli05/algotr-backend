from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.quant import portfolio_engine
from app.quant.regime_engine import RegimeSnapshot


def _sleeve_returns(seed: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=200)
    return pd.DataFrame(
        {
            "trend": rng.normal(0.0005, 0.01, size=200),
            "rotation": rng.normal(0.0004, 0.012, size=200),
            "factor": rng.normal(0.0006, 0.009, size=200),
        },
        index=dates,
    )


def _stressed_regime() -> RegimeSnapshot:
    return RegimeSnapshot(
        as_of=date(2024, 10, 1),
        probabilities={"trending": 0.1, "ranging": 0.1, "volatile": 0.8},
        dominant_regime="volatile",
        volatility_state="stressed",
        annual_volatility=0.35,
        volatility_percentile=0.92,
        trend_strength=-0.20,
        uncertainty=0.58,
    )


@pytest.mark.parametrize("method", ["hrp", "erc", "inverse_vol"])
def test_allocate_sleeves_respects_simplex_and_max_weight(method: str) -> None:
    returns = _sleeve_returns()
    result = portfolio_engine.allocate_sleeves(
        returns,
        method=method,  # type: ignore[arg-type]
        max_sleeve_weight=0.50,
    )
    assert result.method == method
    assert abs(result.gross_exposure - 1.0) < 1e-12
    assert all(0.0 <= w <= 0.50 + 1e-12 for w in result.weights.values())


def test_allocate_sleeves_scales_down_in_stressed_regime() -> None:
    returns = _sleeve_returns()
    result = portfolio_engine.allocate_sleeves(
        returns,
        method="hrp",
        regime=_stressed_regime(),
        stress_scale=0.60,
        uncertainty_penalty=0.50,
    )
    expected_scale = 0.60 * (1.0 - 0.50 * 0.58)
    assert result.regime_scale == pytest.approx(expected_scale)
    assert result.gross_exposure == pytest.approx(expected_scale)
    assert len(result.notes) == 2


def test_look_through_exposure_detects_etf_and_direct_overlap() -> None:
    etf_holdings = {"SPUS": {"AAPL": 0.15, "MSFT": 0.10, "NVDA": 0.08}}
    sectors = {"AAPL": "Information Technology", "MSFT": "Information Technology", "NVDA": "Tech"}
    report = portfolio_engine.look_through_exposure(
        {"SPUS": 0.60, "AAPL": 0.10},
        etf_holdings,
        lambda s: sectors.get(s, "Unclassified"),
        max_single_name=0.15,
        max_sector=0.20,
    )
    assert report.effective_weights["AAPL"] == pytest.approx(0.19)
    assert report.single_name_breaches == {"AAPL": pytest.approx(0.19)}
    assert "Information Technology" in report.sector_breaches


def test_rebalance_weights_respects_band_and_cash_only_simplex() -> None:
    current = {"A": 0.50, "B": 0.50}
    target = {"A": 0.70, "B": 0.48}
    updated = portfolio_engine.rebalance_weights(current, target, band=0.05, trade_rate=1.0)
    assert sum(updated.values()) <= 1.0 + 1e-12
    assert updated["A"] > updated["B"]

    unchanged = portfolio_engine.rebalance_weights(current, {"A": 0.52, "B": 0.48}, band=0.03)
    assert unchanged == pytest.approx(current)
