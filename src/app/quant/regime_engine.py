"""Unified strictly causal Market Regime Engine.

Combines conditional volatility state (GARCH(1,1) / EWMA via `app.quant.risk`),
structural regime probabilities (3-state HMM via `app.quant.regimes`), log-price
trend smoothness (Clenow slope * R^2), and normalized Shannon entropy into one
versioned `RegimeSnapshot`.
"""

import logging
from collections.abc import Mapping
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from app.quant import regimes as hmm_regimes
from app.quant import risk

logger = logging.getLogger(__name__)

RegimeLabel = Literal["trending", "ranging", "volatile"]
VolatilityState = Literal["low", "normal", "stressed"]

MODEL_VERSION = "regime-hmm-garch-v2"
MIN_HMM_OBS = 120
TREND_WINDOW = 90
TRADING_DAYS = 252
LOW_VOL_PCT = 0.33
STRESSED_VOL_PCT = 0.75


class RegimeSnapshot(BaseModel, frozen=True):
    """Point-in-time market regime assessment with explicit uncertainty."""

    as_of: date
    probabilities: dict[str, float]
    dominant_regime: RegimeLabel
    volatility_state: VolatilityState
    annual_volatility: float
    volatility_percentile: float
    trend_strength: float
    uncertainty: float
    model_version: str = MODEL_VERSION


def shannon_uncertainty(probabilities: Mapping[str, float]) -> float:
    """Normalized Shannon entropy in [0.0, 1.0]: 0 is certain, 1 is uniform uncertainty."""
    vals = np.array([max(float(v), 0.0) for v in probabilities.values()], dtype=float)
    k = len(vals)
    total = float(vals.sum())
    if k <= 1 or total <= 0.0:
        return 0.0
    p = vals / total
    nonzero = p[p > 0.0]
    entropy = -float(np.sum(nonzero * np.log(nonzero)))
    return float(np.clip(entropy / np.log(k), 0.0, 1.0))


def trend_strength(
    closes: pd.Series,
    window: int = TREND_WINDOW,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualized log-price OLS slope multiplied by R^2 (Clenow smoothness score)."""
    clean = closes.dropna().astype(float)
    clean = clean[clean > 0.0]
    if len(clean) < window or window < 3:
        return 0.0
    logs = np.log(clean.iloc[-window:].to_numpy(dtype=float))
    x = np.arange(window, dtype=float)
    x_mean = float(x.mean())
    y_mean = float(logs.mean())
    dx = x - x_mean
    dy = logs - y_mean
    denom_x = float(np.dot(dx, dx))
    denom_y = float(np.dot(dy, dy))
    if denom_x <= 0.0 or denom_y <= 0.0:
        return 0.0
    slope = float(np.dot(dx, dy) / denom_x)
    r_squared = float((np.dot(dx, dy) ** 2) / (denom_x * denom_y))
    score = float((np.exp(np.clip(slope * periods_per_year, -5.0, 5.0)) - 1.0) * r_squared)
    return score if np.isfinite(score) else 0.0


def _normalize_probabilities(raw: Mapping[str, float]) -> dict[RegimeLabel, float]:
    labels: tuple[RegimeLabel, ...] = ("trending", "ranging", "volatile")
    clipped = {label: max(float(raw.get(label, 0.0)), 0.0) for label in labels}
    total = sum(clipped.values())
    if total <= 0.0 or not np.isfinite(total):
        return {"trending": 1.0 / 3.0, "ranging": 1.0 / 3.0, "volatile": 1.0 / 3.0}
    return {label: value / total for label, value in clipped.items()}


def _fallback_probabilities(
    vol_state: VolatilityState,
    trend: float,
) -> dict[RegimeLabel, float]:
    if vol_state == "stressed":
        return {"trending": 0.15, "ranging": 0.15, "volatile": 0.70}
    if abs(trend) >= 0.10:
        return {"trending": 0.65, "ranging": 0.25, "volatile": 0.10}
    return {"trending": 0.20, "ranging": 0.60, "volatile": 0.20}


def _to_date(value: object) -> date:
    stamp = pd.Timestamp(str(value))
    found: date = stamp.date()
    return found


def detect_regime(
    closes: pd.Series,
    *,
    as_of: date | None = None,
    min_hmm_obs: int = MIN_HMM_OBS,
    trend_window: int = TREND_WINDOW,
    periods_per_year: int = TRADING_DAYS,
) -> RegimeSnapshot:
    """Compute a strictly causal `RegimeSnapshot` using only closes on or before `as_of`."""
    clean = closes.dropna().astype(float).sort_index()
    clean = clean[clean > 0.0]
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        idx = pd.DatetimeIndex(clean.index)
        idx_naive = idx.tz_convert(None) if idx.tz is not None else idx
        clean = clean.loc[idx_naive.normalize() <= cutoff]
    if clean.empty:
        raise ValueError("Cannot detect market regime from an empty price series")

    snapshot_date = _to_date(clean.index[-1])
    returns = clean.pct_change().dropna()
    cond_vol, next_vol = risk.garch_volatility(returns)
    annual_vol = float(next_vol * np.sqrt(periods_per_year)) if next_vol > 0.0 else 0.0
    if len(cond_vol) > 0 and next_vol > 0.0:
        vol_pct = float((cond_vol.to_numpy(dtype=float) <= next_vol).mean())
    else:
        vol_pct = 0.5
    vol_state: VolatilityState = (
        "low" if vol_pct < LOW_VOL_PCT else "stressed" if vol_pct > STRESSED_VOL_PCT else "normal"
    )

    trend = trend_strength(clean, window=trend_window, periods_per_year=periods_per_year)
    probs: dict[RegimeLabel, float]
    if len(clean) >= min_hmm_obs and float(returns.std(ddof=1)) > 0.0:
        try:
            fitted = hmm_regimes.fit(clean)
            last_row = fitted.probabilities.iloc[-1]
            raw = {str(label): float(val) for label, val in last_row.items()}
            probs = _normalize_probabilities(raw)
        except Exception as exc:
            logger.debug("HMM regime fit failed; using volatility/trend fallback: %s", exc)
            probs = _fallback_probabilities(vol_state, trend)
    else:
        probs = _fallback_probabilities(vol_state, trend)

    dominant = max(probs, key=lambda key: probs[key])
    prob_map: dict[str, float] = {k: float(v) for k, v in probs.items()}
    return RegimeSnapshot(
        as_of=snapshot_date,
        probabilities=prob_map,
        dominant_regime=dominant,
        volatility_state=vol_state,
        annual_volatility=annual_vol,
        volatility_percentile=vol_pct,
        trend_strength=trend,
        uncertainty=shannon_uncertainty(prob_map),
        model_version=MODEL_VERSION,
    )


def expanding_regimes(
    closes: pd.Series,
    *,
    min_obs: int = MIN_HMM_OBS,
    step: int = 21,
) -> list[RegimeSnapshot]:
    """Compute strictly expanding-window `RegimeSnapshot` records every `step` sessions."""
    if step < 1:
        raise ValueError("step must be at least 1")
    clean = closes.dropna().astype(float).sort_index()
    clean = clean[clean > 0.0]
    if len(clean) < min_obs:
        return []
    snapshots: list[RegimeSnapshot] = []
    for end in range(min_obs, len(clean) + 1, step):
        snapshots.append(detect_regime(clean.iloc[:end], min_hmm_obs=min_obs))
    return snapshots
