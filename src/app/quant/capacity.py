"""Strategy Capacity Intelligence estimating net Sharpe decay as AUM scales.

Reuses `conformal.estimate_execution_cost()` to compute square-root market-impact degradation
across an AUM curve, identifying the maximum practical capital (retaining >= 50% of gross
Sharpe within participation limits) and the breakeven AUM where net Sharpe hits zero.
"""

from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel

from app.quant import conformal

TRADING_DAYS = 252
DEFAULT_AUM_GRID: tuple[float, ...] = (
    50_000.0,
    100_000.0,
    250_000.0,
    500_000.0,
    1_000_000.0,
    2_500_000.0,
    5_000_000.0,
    10_000_000.0,
    25_000_000.0,
    50_000_000.0,
    100_000_000.0,
)


class CapacityCurvePoint(BaseModel, frozen=True):
    """Estimated execution cost and net Sharpe at a single AUM level."""

    aum_usd: float
    daily_traded_notional: float
    participation_rate: float
    cost_bps: float
    net_sharpe: float
    sharpe_retention: float


class CapacityReport(BaseModel, frozen=True):
    """Strategy capacity envelope and AUM-versus-Sharpe decay curve."""

    gross_sharpe: float
    annual_vol: float
    annual_turnover: float
    adv_notional: float
    max_practical_aum_usd: float
    breakeven_aum_usd: float | None
    curve: list[CapacityCurvePoint]


def estimate_capacity(
    gross_sharpe: float,
    annual_vol: float,
    annual_turnover: float,
    adv_notional: float,
    *,
    spread_bps: float = 5.0,
    commission_bps: float = 0.0,
    impact_coeff: float = 0.10,
    max_participation: float = 0.05,
    min_retention: float = 0.50,
    aum_grid: Sequence[float] | None = None,
) -> CapacityReport:
    """Estimate strategy capacity curve and practical/breakeven AUM limits."""
    if annual_vol <= 0.0:
        raise ValueError("annual_vol must be > 0")
    if annual_turnover < 0.0:
        raise ValueError("annual_turnover must be >= 0")
    if adv_notional <= 0.0:
        raise ValueError("adv_notional must be > 0")

    daily_vol = annual_vol / float(np.sqrt(TRADING_DAYS))
    grid = sorted(
        float(x) for x in (aum_grid if aum_grid is not None else DEFAULT_AUM_GRID) if x > 0.0
    )
    gross_annual_return = gross_sharpe * annual_vol

    curve: list[CapacityCurvePoint] = []
    max_practical = 0.0
    breakeven: float | None = None

    for aum in grid:
        daily_traded = aum * annual_turnover / float(TRADING_DAYS)
        est = conformal.estimate_execution_cost(
            daily_traded,
            adv_notional,
            daily_vol,
            spread_bps=spread_bps,
            commission_bps=commission_bps,
            impact_coeff=impact_coeff,
        )
        annual_drag = annual_turnover * est.total_cost_bps / 10_000.0
        net_sharpe = float((gross_annual_return - annual_drag) / annual_vol)
        retention = float(net_sharpe / gross_sharpe) if gross_sharpe > 0.0 else 0.0

        curve.append(
            CapacityCurvePoint(
                aum_usd=aum,
                daily_traded_notional=daily_traded,
                participation_rate=est.participation_rate,
                cost_bps=est.total_cost_bps,
                net_sharpe=net_sharpe,
                sharpe_retention=retention,
            )
        )
        if (
            gross_sharpe > 0.0
            and retention >= min_retention
            and est.participation_rate <= max_participation
        ):
            max_practical = max(max_practical, aum)
        if breakeven is None and gross_sharpe > 0.0 and net_sharpe <= 0.0:
            breakeven = aum

    return CapacityReport(
        gross_sharpe=float(gross_sharpe),
        annual_vol=float(annual_vol),
        annual_turnover=float(annual_turnover),
        adv_notional=float(adv_notional),
        max_practical_aum_usd=max_practical,
        breakeven_aum_usd=breakeven,
        curve=curve,
    )
