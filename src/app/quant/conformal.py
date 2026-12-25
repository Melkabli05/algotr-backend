"""Split conformal prediction intervals and square-root execution cost estimation.

Provides finite-sample distribution-free prediction intervals (`SplitConformalRegressor`) and
a square-root market-impact + spread + commission cost model (`estimate_execution_cost`)
for realistic pre-trade transaction cost estimation.
"""

import math
from collections.abc import Sequence
from typing import Self

import numpy as np
import pandas as pd
from pydantic import BaseModel


class ConformalInterval(BaseModel, frozen=True):
    """Distribution-free prediction interval guaranteed at finite-sample level `1 - alpha`."""

    point_forecast: float
    lower: float
    upper: float
    alpha: float
    radius: float
    calibration_size: int


class SplitConformalRegressor:
    """Split conformal predictor using absolute calibration residuals."""

    def __init__(self) -> None:
        self.residuals_: np.ndarray | None = None

    def calibrate(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
    ) -> Self:
        """Store sorted finite absolute residuals from held-out calibration points."""
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_pred, dtype=float).ravel()
        if yt.shape[0] != yp.shape[0]:
            raise ValueError("y_true and y_pred must have the same length")
        mask = np.isfinite(yt) & np.isfinite(yp)
        residuals = np.abs(yt[mask] - yp[mask])
        if residuals.size == 0:
            raise ValueError("No finite calibration residuals available")
        self.residuals_ = np.sort(residuals)
        return self

    def quantile_radius(self, alpha: float = 0.10) -> float:
        """Compute finite-sample conformal radius at miscoverage level `alpha`."""
        if self.residuals_ is None or self.residuals_.size == 0:
            raise RuntimeError("SplitConformalRegressor must be calibrated first")
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        n = self.residuals_.size
        level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(np.quantile(self.residuals_, level, method="higher"))

    def predict_interval(
        self,
        y_pred: np.ndarray | pd.Series | float,
        *,
        alpha: float = 0.10,
    ) -> list[ConformalInterval]:
        """Wrap point forecasts in symmetric `[y - radius, y + radius]` conformal intervals."""
        radius = self.quantile_radius(alpha)
        assert self.residuals_ is not None
        cal_size = int(self.residuals_.size)
        preds = np.atleast_1d(np.asarray(y_pred, dtype=float)).ravel()
        return [
            ConformalInterval(
                point_forecast=float(p),
                lower=float(p - radius),
                upper=float(p + radius),
                alpha=float(alpha),
                radius=radius,
                calibration_size=cal_size,
            )
            for p in preds
        ]

    @staticmethod
    def empirical_coverage(
        y_true: np.ndarray | pd.Series,
        intervals: Sequence[ConformalInterval],
    ) -> float:
        """Return fraction of realized values contained within `[lower, upper]`."""
        yt = np.asarray(y_true, dtype=float).ravel()
        if len(yt) != len(intervals):
            raise ValueError("y_true and intervals must have the same length")
        if len(intervals) == 0:
            return 0.0
        hits = sum(
            1 for y, iv in zip(yt, intervals, strict=True) if iv.lower <= float(y) <= iv.upper
        )
        return float(hits / len(intervals))


class ExecutionCostEstimate(BaseModel, frozen=True):
    """Breakdown of estimated commission, half-spread, and square-root market impact."""

    order_notional: float
    adv_notional: float
    participation_rate: float
    commission_bps: float
    spread_bps: float
    market_impact_bps: float
    total_cost_bps: float
    total_cost_usd: float


def estimate_execution_cost(
    order_notional: float,
    adv_notional: float,
    daily_vol: float,
    *,
    spread_bps: float = 5.0,
    commission_bps: float = 0.0,
    impact_coeff: float = 0.10,
) -> ExecutionCostEstimate:
    """Estimate round-trip-consistent one-way execution cost via square-root market impact.

    Total cost (bps) equals:
    `commission_bps + 0.5 * spread_bps + impact_coeff * daily_vol * sqrt(Q / ADV) * 1e4`.
    """
    if order_notional < 0.0:
        raise ValueError("order_notional must be >= 0")
    if adv_notional <= 0.0:
        raise ValueError("adv_notional must be > 0")
    if daily_vol < 0.0:
        raise ValueError("daily_vol must be >= 0")
    if spread_bps < 0.0 or commission_bps < 0.0 or impact_coeff < 0.0:
        raise ValueError("cost parameters must be >= 0")

    participation = float(order_notional / adv_notional)
    half_spread = 0.5 * float(spread_bps)
    impact_bps = float(impact_coeff * daily_vol * math.sqrt(participation) * 10_000.0)
    total_bps = float(commission_bps) + half_spread + impact_bps
    total_usd = float(order_notional * total_bps / 10_000.0)

    return ExecutionCostEstimate(
        order_notional=float(order_notional),
        adv_notional=float(adv_notional),
        participation_rate=participation,
        commission_bps=float(commission_bps),
        spread_bps=half_spread,
        market_impact_bps=impact_bps,
        total_cost_bps=total_bps,
        total_cost_usd=total_usd,
    )
