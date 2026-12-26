"""Offline calibration of execution costs using caller-provided actual fill evidence."""

from datetime import datetime

import numpy as np
import pandas as pd

from app.features.systematic.execution import signed_bps
from app.features.systematic.research_panel import _hash, _timestamps, _unique


def calibrate(
    raw: pd.DataFrame,
    *,
    cutoff: datetime,
    as_of: datetime,
    provenance: str,
    min_train: int = 30,
    min_test: int = 10,
) -> dict[str, object]:
    """Fit a conservative cost quantile on prior fills, then score later observed fills.

    Input reference prices must be executable and known at the respective decision;
    fees must be actual reported fees, not a configured assumption. No automatic adoption.
    """
    if cutoff.utcoffset() is None or as_of.utcoffset() is None or cutoff >= as_of:
        raise ValueError("Explicit timezone-aware chronological calibration cutoffs required")
    if not provenance.strip() or min_train < 10 or min_test < 5:
        raise ValueError("Invalid calibration sample sizes or provenance")
    frame = _timestamps(raw, ("decision_at", "filled_at", "available_at"))
    _unique(frame, ["fill_id"])
    if (
        not frame["asset_class"].isin(["stock", "crypto"]).all()
        or not frame["side"].isin(["buy", "sell"]).all()
        or (frame["decision_at"] > frame["filled_at"]).any()
        or (frame["filled_at"] > frame["available_at"]).any()
    ):
        raise ValueError("Invalid execution timing, asset class or side")
    for name in ("quantity", "reference_price", "filled_price", "fee_usd"):
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"Missing/nonfinite execution evidence: {name}")
    if (frame[["quantity", "reference_price", "filled_price"]] <= 0).any().any() or (
        frame["fee_usd"] < 0
    ).any():
        raise ValueError("Invalid quantity, price or fee")
    known = frame.loc[frame["available_at"] <= as_of].copy()
    known["notional"] = known["quantity"] * known["reference_price"]
    known["cost_bps"] = [
        signed_bps(row.side, row.filled_price, row.reference_price)
        + row.fee_usd / (row.quantity * row.reference_price) * 10_000
        for row in known.itertuples(index=False)
    ]
    if not np.isfinite(known[["notional", "cost_bps"]]).all().all():
        raise ValueError("Nonfinite derived execution costs")
    groups: list[dict[str, object]] = []
    for asset in ("stock", "crypto"):
        for side in ("buy", "sell"):
            group = known.loc[(known["asset_class"] == asset) & (known["side"] == side)]
            train = group.loc[group["available_at"] < cutoff]
            test = group.loc[group["decision_at"] >= cutoff]
            result: dict[str, object] = {
                "asset_class": asset,
                "side": side,
                "training_fills": len(train),
                "holdout_fills": len(test),
                "status": "blocked_data",
            }
            if len(train) >= min_train and len(test) >= min_test:
                # A cost budget cannot rely on favorable negative slippage.
                budget = max(0.0, float(train["cost_bps"].quantile(0.90)))
                result.update(
                    {
                        "status": "evaluated",
                        "training_p50_bps": float(train["cost_bps"].median()),
                        "training_p90_budget_bps": budget,
                        "holdout_notional_weighted_mean_bps": float(
                            np.average(test["cost_bps"], weights=test["notional"])
                        ),
                        "holdout_budget_exceedance_rate": float((test["cost_bps"] > budget).mean()),
                    }
                )
            groups.append(result)
    return {
        "provenance": provenance,
        "source_sha256": _hash(raw),
        "cutoff": cutoff.isoformat(),
        "as_of": as_of.isoformat(),
        "observations_after_as_of": int(len(frame) - len(known)),
        "groups": groups,
        "status": "evaluated"
        if any(g["status"] == "evaluated" for g in groups)
        else "blocked_data",
        "trading_eligible": False,
    }
