"""Portfolio Intelligence Engine: sleeve allocation, look-through exposure, and rebalancing.

Converts strategy return streams and target weights into diversified, long-only, cash-only
portfolios respecting Shariah no-leverage constraints (sum <= 1.0), single-name and sector
look-through concentration limits, and regime-aware exposure scaling.
"""

from collections.abc import Callable, Mapping
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from app.quant import allocation
from app.quant.regime_engine import RegimeSnapshot

AllocationMethod = Literal["hrp", "erc", "inverse_vol"]
UNCAPPED_SECTORS = frozenset({"Fund", "Crypto", "Unclassified"})


class SleeveAllocation(BaseModel, frozen=True):
    """Result of allocating capital across uncorrelated strategy sleeves."""

    weights: dict[str, float]
    gross_exposure: float
    method: AllocationMethod
    regime_scale: float
    notes: list[str]


class ConcentrationReport(BaseModel, frozen=True):
    """Effective single-name and sector exposures after expanding ETF holdings."""

    effective_weights: dict[str, float]
    sector_weights: dict[str, float]
    single_name_breaches: dict[str, float]
    sector_breaches: dict[str, float]


def bounded_simplex(
    weights: np.ndarray,
    *,
    max_weight: float = 1.0,
    gross_cap: float = 1.0,
) -> np.ndarray:
    """Project non-negative weights onto {w >= 0, w_i <= max_weight, sum(w) <= gross_cap}."""
    arr = np.maximum(np.asarray(weights, dtype=float), 0.0)
    n = len(arr)
    if n == 0:
        return np.array([], dtype=float)
    target_sum = max(0.0, min(float(gross_cap), n * max(float(max_weight), 0.0)))
    total = float(arr.sum())
    if target_sum <= 0.0 or total <= 0.0 or not np.isfinite(total):
        return np.zeros(n, dtype=float)

    scaled = arr * (target_sum / total)
    if max_weight >= target_sum:
        return np.asarray(scaled, dtype=float)

    result = np.zeros(n, dtype=float)
    free = np.ones(n, dtype=bool)
    remaining = target_sum
    for _ in range(n):
        if not free.any():
            break
        free_sum = float(scaled[free].sum())
        if free_sum <= 0.0:
            share = min(max_weight, remaining / int(free.sum()))
            result[free] = share
            break
        proposal = scaled[free] * (remaining / free_sum)
        over = proposal > max_weight + 1e-12
        if not over.any():
            result[free] = np.minimum(proposal, max_weight)
            break
        free_indices = np.flatnonzero(free)
        capped_indices = free_indices[over]
        result[capped_indices] = max_weight
        free[capped_indices] = False
        remaining = max(0.0, target_sum - float(result[~free].sum()))
    return result


def _inverse_volatility(covariance: np.ndarray) -> np.ndarray:
    n = covariance.shape[0]
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.ones(1, dtype=float)
    diag = np.maximum(np.diag(covariance), 0.0)
    std = np.sqrt(diag)
    if np.any(std <= 0.0):
        return np.full(n, 1.0 / n, dtype=float)
    inv = 1.0 / std
    return np.asarray(inv / inv.sum(), dtype=float)


def allocate_sleeves(
    sleeve_returns: pd.DataFrame,
    *,
    method: AllocationMethod = "hrp",
    shrinkage: float = 0.2,
    max_sleeve_weight: float = 1.0,
    regime: RegimeSnapshot | None = None,
    stress_scale: float = 0.70,
    uncertainty_penalty: float = 0.0,
) -> SleeveAllocation:
    """Allocate capital across strategy sleeves using HRP, ERC, or inverse volatility."""
    names = [str(col) for col in sleeve_returns.columns]
    n = len(names)
    notes: list[str] = []
    if n == 0:
        return SleeveAllocation(
            weights={}, gross_exposure=0.0, method=method, regime_scale=1.0, notes=notes
        )

    clean = sleeve_returns.dropna(how="all")
    if n == 1:
        base = np.ones(1, dtype=float)
    elif len(clean) < 2:
        base = np.full(n, 1.0 / n, dtype=float)
        notes.append("Insufficient sleeve history; defaulted to equal weights")
    else:
        cov = allocation.shrink_covariance(clean, intensity=shrinkage)
        if method == "hrp":
            base = allocation.hierarchical_risk_parity(cov)
        elif method == "erc":
            base = allocation.equal_risk(cov)
        else:
            base = _inverse_volatility(cov)

    regime_scale = 1.0
    if regime is not None:
        if regime.volatility_state == "stressed":
            regime_scale *= float(np.clip(stress_scale, 0.0, 1.0))
            notes.append(f"Stressed volatility regime scaled gross exposure to {regime_scale:.0%}")
        if uncertainty_penalty > 0.0:
            penalty_factor = max(0.25, 1.0 - uncertainty_penalty * regime.uncertainty)
            regime_scale *= penalty_factor
            notes.append(
                f"Regime uncertainty {regime.uncertainty:.2f} applied factor {penalty_factor:.2f}"
            )

    gross_cap = min(1.0, regime_scale)
    final = bounded_simplex(base, max_weight=max_sleeve_weight, gross_cap=gross_cap)
    weight_map = {name: float(w) for name, w in zip(names, final, strict=True)}
    return SleeveAllocation(
        weights=weight_map,
        gross_exposure=float(sum(weight_map.values())),
        method=method,
        regime_scale=float(regime_scale),
        notes=notes,
    )


def look_through_exposure(
    weights: Mapping[str, float],
    etf_holdings: Mapping[str, Mapping[str, float]],
    sector_of: Callable[[str], str],
    *,
    max_single_name: float = 0.15,
    max_sector: float = 0.40,
) -> ConcentrationReport:
    """Compute effective single-name and sector exposures by expanding held ETFs."""
    effective: dict[str, float] = {}
    for symbol, weight in weights.items():
        if weight == 0.0:
            continue
        constituents = etf_holdings.get(symbol)
        if constituents:
            for member, share in constituents.items():
                effective[member] = effective.get(member, 0.0) + float(weight) * float(share)
        else:
            effective[symbol] = effective.get(symbol, 0.0) + float(weight)

    sectors: dict[str, float] = {}
    for member, weight in effective.items():
        sector = sector_of(member)
        sectors[sector] = sectors.get(sector, 0.0) + weight

    single_breaches = {
        name: weight for name, weight in sorted(effective.items()) if weight > max_single_name
    }
    sector_breaches = {
        sector: weight
        for sector, weight in sorted(sectors.items())
        if weight > max_sector and sector not in UNCAPPED_SECTORS
    }
    return ConcentrationReport(
        effective_weights=effective,
        sector_weights=sectors,
        single_name_breaches=single_breaches,
        sector_breaches=sector_breaches,
    )


def rebalance_weights(
    current: Mapping[str, float],
    target: Mapping[str, float],
    *,
    band: float = 0.02,
    trade_rate: float = 1.0,
) -> dict[str, float]:
    """Transaction-cost-aware partial adjustment with no-trade band and simplex invariant."""
    rate = float(np.clip(trade_rate, 0.0, 1.0))
    symbols = sorted(set(current) | set(target))
    updated: dict[str, float] = {}
    for symbol in symbols:
        cur = max(0.0, float(current.get(symbol, 0.0)))
        aim = max(0.0, float(target.get(symbol, 0.0)))
        step = cur + rate * (aim - cur)
        updated[symbol] = cur if abs(step - cur) <= band else step
    total = sum(updated.values())
    if total > 1.0:
        updated = {name: weight / total for name, weight in updated.items()}
    return {name: weight for name, weight in updated.items() if weight > 0.0}
