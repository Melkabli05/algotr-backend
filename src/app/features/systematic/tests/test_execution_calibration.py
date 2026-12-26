from datetime import UTC, datetime

import pandas as pd
import pytest

from app.features.systematic.execution_calibration import calibrate


def fills() -> pd.DataFrame:
    """Synthetic fill records test the accounting and temporal split, not market performance."""
    rows = []
    for i, stamp in enumerate(pd.date_range("2024-01-01T12:00:00Z", periods=50)):
        rows.append(
            {
                "fill_id": str(i),
                "asset_class": "stock",
                "side": "buy",
                "quantity": 10,
                "reference_price": 100,
                "filled_price": 100.1,
                "fee_usd": 1,
                "decision_at": stamp,
                "filled_at": stamp + pd.Timedelta(minutes=1),
                "available_at": stamp + pd.Timedelta(minutes=2),
            }
        )
    return pd.DataFrame(rows)


def test_calibration_is_temporal_and_uses_actual_fee() -> None:
    frame = fills()
    cutoff = datetime(2024, 2, 1, tzinfo=UTC)
    as_of = datetime(2024, 2, 15, tzinfo=UTC)
    report = calibrate(frame, cutoff=cutoff, as_of=as_of, provenance="fixture")
    assert report["trading_eligible"] is False
    assert report["status"] == "evaluated"
    assert report["observations_after_as_of"] == 5
    groups = report["groups"]
    assert isinstance(groups, list)
    stock = groups[0]
    assert stock["training_fills"] == 31
    assert stock["holdout_fills"] == 14
    assert stock["training_p90_budget_bps"] == pytest.approx(20)
    frame.loc[frame["decision_at"] >= cutoff, "filled_price"] = 101
    second = calibrate(frame, cutoff=cutoff, as_of=as_of, provenance="fixture")
    assert isinstance(second["groups"], list)
    assert second["groups"][0]["training_p90_budget_bps"] == stock["training_p90_budget_bps"]
    assert second["groups"][0]["holdout_budget_exceedance_rate"] == 1
    assert groups[1]["status"] == "blocked_data"


def test_missing_fees_or_insufficient_samples_fail_closed() -> None:
    frame = fills()
    cutoff = datetime(2024, 2, 1, tzinfo=UTC)
    as_of = datetime(2024, 2, 15, tzinfo=UTC)
    assert (
        calibrate(frame.iloc[:3], cutoff=cutoff, as_of=as_of, provenance="fixture")["status"]
        == "blocked_data"
    )
    frame.loc[0, "fee_usd"] = float("nan")
    with pytest.raises(ValueError, match="Missing/nonfinite"):
        calibrate(frame, cutoff=cutoff, as_of=as_of, provenance="fixture")
