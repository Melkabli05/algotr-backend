"""Performance attribution, regime breakdown, and correlation-shock stress testing."""

from collections.abc import Mapping

import empyrical
import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy import stats

TRADING_DAYS = 252
DEFAULT_SHOCKS: dict[str, float] = {
    "market_crash_-20pct": -0.20,
    "severe_crash_-35pct": -0.35,
}


class BenchmarkAttribution(BaseModel, frozen=True):
    """CAPM-style benchmark attribution and up/down capture ratios."""

    beta: float
    alpha_annual: float
    r_squared: float
    tracking_error: float
    information_ratio: float
    up_capture: float
    down_capture: float
    observations: int


class RegimePerformance(BaseModel, frozen=True):
    """Strategy performance summary conditioned on a single market regime label."""

    regime: str
    days: int
    share: float
    mean_daily: float
    annual_volatility: float
    sharpe: float
    max_drawdown: float


class StressScenario(BaseModel, frozen=True):
    """Estimated linear portfolio return under one shock scenario."""

    name: str
    portfolio_return: float


class StressReport(BaseModel, frozen=True):
    """Portfolio shock returns and correlation-breakdown volatility stress report."""

    scenarios: list[StressScenario]
    base_annual_vol: float
    stressed_annual_vol: float
    correlation_shock: float
    stressed_var_99_1d: float


def asset_attribution(weights: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.Series:
    """Strictly causal total return contribution per asset using lagged weights."""
    dates = weights.index.intersection(asset_returns.index)
    cols = weights.columns.intersection(asset_returns.columns)
    if len(dates) == 0 or len(cols) == 0:
        return pd.Series(dtype=float)
    w = weights.loc[dates, cols].shift(1).fillna(0.0)
    r = asset_returns.loc[dates, cols].fillna(0.0)
    return (w * r).sum(axis=0).astype(float)


def benchmark_attribution(
    strategy: pd.Series,
    benchmark: pd.Series,
    *,
    periods_per_year: int = TRADING_DAYS,
    risk_free: float = 0.0,
) -> BenchmarkAttribution:
    """Compute beta, annualized alpha, R^2, tracking error, IR, and up/down capture."""
    aligned = pd.concat(
        [strategy.rename("s"), benchmark.rename("b")],
        axis=1,
        join="inner",
    ).dropna()
    n = len(aligned)
    if n < 2:
        return BenchmarkAttribution(
            beta=0.0,
            alpha_annual=0.0,
            r_squared=0.0,
            tracking_error=0.0,
            information_ratio=0.0,
            up_capture=0.0,
            down_capture=0.0,
            observations=n,
        )
    s = aligned["s"].to_numpy(dtype=float)
    b = aligned["b"].to_numpy(dtype=float)
    s_ex = s - risk_free
    b_ex = b - risk_free
    b_var = float(np.var(b_ex, ddof=1))
    s_var = float(np.var(s_ex, ddof=1))
    if b_var > 0.0:
        cov = float(np.cov(s_ex, b_ex, ddof=1)[0, 1])
        beta = cov / b_var
        r_sq = (cov**2) / (b_var * s_var) if s_var > 0.0 else 0.0
    else:
        beta = 0.0
        r_sq = 0.0
    alpha_annual = float((np.mean(s_ex) - beta * np.mean(b_ex)) * periods_per_year)
    active = s - b
    te = float(np.std(active, ddof=1) * np.sqrt(periods_per_year))
    ir = float(np.mean(active) * periods_per_year / te) if te > 0.0 else 0.0

    up = b > 0.0
    down = b < 0.0
    up_cap = float(np.mean(s[up]) / np.mean(b[up])) if up.any() and np.mean(b[up]) != 0.0 else 0.0
    down_cap = (
        float(np.mean(s[down]) / np.mean(b[down]))
        if down.any() and np.mean(b[down]) != 0.0
        else 0.0
    )
    return BenchmarkAttribution(
        beta=float(beta),
        alpha_annual=alpha_annual,
        r_squared=float(np.clip(r_sq, 0.0, 1.0)),
        tracking_error=te,
        information_ratio=ir,
        up_capture=up_cap,
        down_capture=down_cap,
        observations=n,
    )


def regime_attribution(
    strategy: pd.Series,
    regimes: pd.Series,
    *,
    periods_per_year: int = TRADING_DAYS,
) -> list[RegimePerformance]:
    """Summarize strategy returns, volatility, Sharpe, and drawdown within each regime."""
    aligned = pd.concat(
        [strategy.rename("r"), regimes.rename("regime")],
        axis=1,
        join="inner",
    ).dropna()
    total_days = len(aligned)
    if total_days == 0:
        return []
    results: list[RegimePerformance] = []
    for label, group in sorted(aligned.groupby(aligned["regime"].astype(str))):
        rets = group["r"].astype(float)
        days = len(rets)
        std = float(rets.std(ddof=1)) if days >= 2 else 0.0
        ann_vol = float(std * np.sqrt(periods_per_year))
        sharpe = float(rets.mean() / std * np.sqrt(periods_per_year)) if std > 0.0 else 0.0
        dd = float(empyrical.max_drawdown(rets)) if days >= 1 else 0.0
        results.append(
            RegimePerformance(
                regime=str(label),
                days=days,
                share=days / total_days,
                mean_daily=float(rets.mean()),
                annual_volatility=ann_vol,
                sharpe=sharpe if np.isfinite(sharpe) else 0.0,
                max_drawdown=dd if np.isfinite(dd) else 0.0,
            )
        )
    return results


def stress_test(
    weights: Mapping[str, float],
    asset_returns: pd.DataFrame,
    *,
    shocks: Mapping[str, Mapping[str, float]] | None = None,
    correlation_shock: float = 0.90,
    periods_per_year: int = TRADING_DAYS,
) -> StressReport:
    """Evaluate portfolio shock scenarios and correlation-breakdown volatility stress."""
    symbols = [symbol for symbol, w in weights.items() if w != 0.0]
    scenarios: list[StressScenario] = []
    if shocks is not None:
        for name, asset_shocks in shocks.items():
            impact = sum(
                float(weights.get(sym, 0.0)) * float(asset_shocks.get(sym, 0.0)) for sym in symbols
            )
            scenarios.append(StressScenario(name=name, portfolio_return=float(impact)))
    else:
        gross = sum(float(weights.get(sym, 0.0)) for sym in symbols)
        for name, uniform_shock in DEFAULT_SHOCKS.items():
            scenarios.append(
                StressScenario(name=name, portfolio_return=float(gross * uniform_shock))
            )

    present = [sym for sym in symbols if sym in asset_returns.columns]
    if not present or len(asset_returns[present].dropna(how="all")) < 2:
        return StressReport(
            scenarios=scenarios,
            base_annual_vol=0.0,
            stressed_annual_vol=0.0,
            correlation_shock=correlation_shock,
            stressed_var_99_1d=0.0,
        )

    sub = asset_returns[present].fillna(0.0)
    w = np.array([float(weights[sym]) for sym in present], dtype=float)
    cov = np.asarray(sub.cov(ddof=1).to_numpy(), dtype=float)
    base_var = max(float(w @ cov @ w), 0.0)
    base_annual_vol = float(np.sqrt(base_var * periods_per_year))

    std = np.sqrt(np.maximum(np.diag(cov), 0.0))
    n = len(present)
    shocked_corr = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            denom = std[i] * std[j]
            rho = float(cov[i, j] / denom) if denom > 0.0 else 0.0
            stressed_rho = float(np.clip(max(rho, correlation_shock), -1.0, 1.0))
            shocked_corr[i, j] = stressed_rho
            shocked_corr[j, i] = stressed_rho
    cov_shocked = np.outer(std, std) * shocked_corr
    stressed_daily_var = max(float(w @ cov_shocked @ w), 0.0)
    stressed_daily_vol = float(np.sqrt(stressed_daily_var))
    stressed_annual_vol = float(stressed_daily_vol * np.sqrt(periods_per_year))
    z_99 = float(abs(stats.norm.ppf(0.01)))
    return StressReport(
        scenarios=scenarios,
        base_annual_vol=base_annual_vol,
        stressed_annual_vol=stressed_annual_vol,
        correlation_shock=correlation_shock,
        stressed_var_99_1d=float(z_99 * stressed_daily_vol),
    )
