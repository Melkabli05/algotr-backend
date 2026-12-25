import numpy as np
import pandas as pd
import pytest

from trading_node import validate


def prices(symbols: dict[str, float], days: int = 400, drift: float = 0.0006) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=days)
    rng = np.random.default_rng(3)
    rows = []
    for symbol, base in symbols.items():
        closes = base * np.exp(np.cumsum(rng.normal(drift, 0.01, days)))
        opens = np.r_[closes[0], closes[:-1]] * (1 + rng.normal(0, 0.002, days))
        rows += [
            {"date": day.strftime("%Y-%m-%d"), "symbol": symbol, "open": o, "close": c}
            for day, o, c in zip(dates, opens, closes, strict=True)
        ]
    return pd.DataFrame(rows)


def test_nothing_trades_until_the_average_exists_then_the_rule_holds_and_pays_fees() -> None:
    found = validate.run(prices({"SPUS": 40.0, "HLAL": 50.0}), 200, 5, legacy=True)
    equity = [value for _, value in found["equity"]]
    assert len(equity) == 400
    assert all(value == validate.CASH for value in equity[:199])
    assert found["orders"] >= found["fills"] > 0
    assert found["commissions"] > 0


def test_a_coin_trades_in_fractions() -> None:
    found = validate.run(prices({"BTC/USD": 20_000.0}, days=300), 200, 25, legacy=True)
    assert found["fills"] > 0
    assert found["equity"][-1][1] != validate.CASH


def test_a_commission_cell_is_read_in_either_shape() -> None:
    assert validate.paid(["49.99 USD"]) == 49.99
    assert validate.paid("[1.50 USD]") == 1.5


def test_parity_summary_measures_exact_match_and_divergence() -> None:
    equity = [
        ["2025-01-01", 100.0],
        ["2025-01-02", 101.0],
        ["2025-01-03", 103.02],
    ]
    vec_exact = pd.Series(
        [0.01, 0.02],
        index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
    )
    exact = validate.parity_summary(equity, vec_exact)
    assert exact["days"] == 2.0
    assert exact["max_daily_return_diff"] is not None
    assert exact["max_daily_return_diff"] < 1e-12
    assert exact["cumulative_return_gap"] is not None
    assert exact["cumulative_return_gap"] < 1e-12

    vec_diff = pd.Series(
        [0.02, 0.01],
        index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
    )
    divergent = validate.parity_summary(equity, vec_diff)
    assert divergent["max_daily_return_diff"] is not None
    assert divergent["max_daily_return_diff"] > 0.009


def test_parity_insufficient_overlap_is_unknown_not_zero() -> None:
    result = validate.parity_summary(
        [["2025-01-01", 100.0], ["2025-01-02", 101.0]],
        pd.Series([0.01], index=pd.to_datetime(["2025-02-01"])),
    )
    assert result["days"] == 0
    assert result["max_daily_return_diff"] is None


def test_recorded_bar_path_requires_ohlcv_and_availability() -> None:
    fixture = prices({"SPUS": 40.0}, days=40)
    with pytest.raises(ValueError, match="Blocked by data"):
        validate.run(fixture, 10, 5)
    fixture["high"] = fixture[["open", "close"]].max(axis=1) * 1.01
    fixture["low"] = fixture[["open", "close"]].min(axis=1) * 0.99
    fixture["volume"] = 100_000
    fixture["close_at"] = fixture["date"] + "T21:00:00Z"
    fixture["available_at"] = fixture["date"] + "T21:01:00Z"
    result = validate.run(fixture, 10, 5)
    assert result["trading_eligible"] is False
    assert result["execution_assumptions"].startswith("recorded OHLCV")
    fixture.loc[0, "available_at"] = "2020-01-01T00:00:00Z"
    with pytest.raises(ValueError, match="availability"):
        validate.run(fixture, 10, 5)
