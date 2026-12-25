from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from app.features.systematic.schemas import StrategySpec

VOLATILITY_WINDOW = 20


class Signal(BaseModel, frozen=True):
    """Minimal standardized signal contract shared across systematic, scanner, and ML sleeves."""

    symbol: str
    as_of: date
    name: str
    value: float
    direction: Literal[-1, 0, 1]
    horizon_days: int
    version: str
    source: Literal["systematic", "scanner", "ml"]


def sma_trend(close: pd.Series, window: int) -> pd.Series:
    """1 while the close is above its trailing average, else 0."""
    return (close > close.rolling(window).mean()).astype(float)


def donchian_state(close: pd.Series, lookback: int) -> pd.Series:
    """Long on a close above the prior `lookback`-day high, out below a trailing midpoint stop."""
    high = close.rolling(lookback).max()
    midpoint = (high + close.rolling(lookback).min()) / 2
    breakout = high.shift(1).to_numpy()
    prices, midpoints = close.to_numpy(), midpoint.to_numpy()
    state = np.zeros(len(close))
    holding, stop = False, -np.inf
    for index, price in enumerate(prices):
        if holding:
            stop = max(stop, midpoints[index])
            holding = price >= stop
        elif price > breakout[index]:
            holding, stop = True, midpoints[index]
        state[index] = holding
    return pd.Series(state, index=close.index)


def donchian_ensemble(close: pd.Series, lookbacks: list[int]) -> pd.Series:
    return pd.concat([donchian_state(close, n) for n in lookbacks], axis=1).mean(axis=1)


def trend_votes(close: pd.Series, lookbacks: list[int]) -> pd.Series:
    """The share of the trend windows in which the close is above its average, from 0 to 1."""
    return pd.concat([sma_trend(close, n) for n in lookbacks], axis=1).mean(axis=1)


def volatility_scale(
    closes: pd.DataFrame,
    target_vol: float,
    periods_per_year: int,
    window: int = VOLATILITY_WINDOW,
    portfolio_weights: pd.DataFrame | None = None,
) -> pd.Series:
    """Exposure targeting `target_vol`, capped at 1 (no leverage).

    Uses actual `portfolio_weights` returns when provided so concentrated or rotated strategies
    are sized by their own realized volatility rather than an equal-weight universe basket. Zero
    or non-finite realized volatility scales exposure to 0.0 instead of 1.0.
    """
    returns = closes.pct_change()
    if portfolio_weights is not None:
        aligned = portfolio_weights.reindex(index=returns.index, columns=returns.columns).fillna(
            0.0
        )
        # Use lagged weights (known before day t's return) to avoid look-ahead bias.
        basket = (aligned.shift(1).fillna(0.0) * returns).sum(axis=1)
    else:
        basket = returns.mean(axis=1)
    realized = basket.rolling(window).std() * np.sqrt(periods_per_year)
    return (target_vol / realized).clip(lower=0.0, upper=1.0).fillna(0.0)


def momentum_selection(closes: pd.DataFrame, window: int, top_n: int) -> pd.DataFrame:
    """Dual momentum: the `top_n` best performers over `window` days, only if they gained."""
    gain = closes.pct_change(window)
    rank = gain.rank(axis=1, ascending=False, method="first")
    return ((rank <= top_n) & (gain > 0)).astype(float) / top_n


def no_trade_band(aim: pd.DataFrame, width: float) -> pd.DataFrame:
    """Hold each weight until the aim moves more than `width` away, preserving sum <= 1."""
    targets = aim.to_numpy()
    held = np.zeros(targets.shape)
    current = np.zeros(targets.shape[1])
    for index, row in enumerate(targets):
        updated = np.where(np.abs(row - current) > width, row, current)
        total = float(updated.sum())
        if total > 1.0:
            # Project back onto the long-only cash-only simplex (no implicit margin/leverage).
            updated = updated / total
        current = updated
        held[index] = current
    return pd.DataFrame(held, index=aim.index, columns=aim.columns)


def partial_adjustment(aim: pd.DataFrame, rate: float) -> pd.DataFrame:
    """Move each weight `rate` of the way to its aim every day (Garleanu and Pedersen, 2013)."""
    return aim.ewm(alpha=rate, adjust=False).mean()


def raw_weights(closes: pd.DataFrame, spec: StrategySpec) -> pd.DataFrame:
    if spec.signal == "momentum":
        return momentum_selection(closes, spec.window, spec.top_n)
    count = len(closes.columns)
    if spec.signal == "sma":
        return pd.DataFrame({s: sma_trend(closes[s], spec.window) for s in closes}) / count
    if spec.signal == "multitrend":
        return pd.DataFrame({s: trend_votes(closes[s], spec.lookbacks) for s in closes}) / count
    return pd.DataFrame({s: donchian_ensemble(closes[s], spec.lookbacks) for s in closes}) / count


def weights(closes: pd.DataFrame, spec: StrategySpec) -> pd.DataFrame:
    """Share of the strategy's capital each asset should hold at every close, summing to at most 1.

    With a `target_vol` the exposure is scaled to that annual volatility and never above 1x, so
    risk stays steady and nothing is borrowed. Each row uses only prices up to that close.
    """
    raw = raw_weights(closes, spec)
    if spec.target_vol is not None:
        scale = volatility_scale(
            closes,
            spec.target_vol,
            spec.periods_per_year,
            spec.vol_window,
            portfolio_weights=raw,
        )
        raw = raw.mul(scale, axis=0)
    if spec.trade_rate < 1.0:
        raw = partial_adjustment(raw, spec.trade_rate)
    return no_trade_band(raw, spec.band) if spec.band else raw


def warmup_days(spec: StrategySpec) -> int:
    """Bars a rule needs before its first valid weight."""
    longest = max(spec.lookbacks) if spec.signal in ("donchian", "multitrend") else spec.window
    return longest + max(VOLATILITY_WINDOW, spec.vol_window)
