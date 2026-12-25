"""Scenario & Probability Engine and Portfolio Digital Twin.

Estimates forward return distributions using Filtered Historical Simulation (GARCH(1,1)/EWMA
conditional volatility with empirical standardized residuals), measures effective factor
concentration via PCA variance shares, computes marginal portfolio impact of a proposed trade,
and evaluates standardized what-if stress scenarios (volatility doubling, correlation
convergence, single-position gaps, and broad market crashes).
"""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy import stats

from app.quant import attribution, portfolio_engine, risk

TRADING_DAYS = 252
DEFAULT_HORIZON_DAYS = 21
DEFAULT_PATHS = 2000


class OutcomeDistribution(BaseModel, frozen=True):
    """Simulated forward cumulative return distribution over `horizon_days`."""

    horizon_days: int
    paths: int
    prob_positive: float
    expected_return: float
    median_return: float
    p05: float
    p25: float
    p75: float
    p95: float
    var_95: float
    var_99: float
    expected_shortfall_95: float
    expected_shortfall_99: float
    prob_breach_limit: float | None = None
    loss_limit: float | None = None
    volatility_forecast: float


class WhatIfResult(BaseModel, frozen=True):
    """Result of one deterministic digital-twin stress scenario."""

    name: str
    description: str
    portfolio_return: float | None = None
    annual_vol: float | None = None
    var_99_1d: float | None = None
    detail: str


class PortfolioImpact(BaseModel, frozen=True):
    """Marginal risk and look-through concentration impact of changing one position."""

    instrument: str
    current_weight: float
    proposed_weight: float
    delta_weight: float
    gross_before: float
    gross_after: float
    vol_before: float
    vol_after: float
    delta_vol: float
    var_99_1d_before: float
    var_99_1d_after: float
    single_name_breaches: dict[str, float]
    sector_breaches: dict[str, float]


class DigitalTwinReport(BaseModel, frozen=True):
    """Continuously evaluable risk twin of the current portfolio."""

    weights: dict[str, float]
    gross_exposure: float
    base_annual_vol: float
    base_var_99_1d: float
    distribution: OutcomeDistribution
    what_ifs: list[WhatIfResult]
    factor_variance_shares: list[float]
    effective_num_factors: float
    single_name_breaches: dict[str, float]
    sector_breaches: dict[str, float]


def _empty_distribution(
    horizon_days: int,
    loss_limit: float | None,
) -> OutcomeDistribution:
    return OutcomeDistribution(
        horizon_days=horizon_days,
        paths=0,
        prob_positive=0.0,
        expected_return=0.0,
        median_return=0.0,
        p05=0.0,
        p25=0.0,
        p75=0.0,
        p95=0.0,
        var_95=0.0,
        var_99=0.0,
        expected_shortfall_95=0.0,
        expected_shortfall_99=0.0,
        prob_breach_limit=0.0 if loss_limit is not None else None,
        loss_limit=loss_limit,
        volatility_forecast=0.0,
    )


def simulate_distribution(
    returns: pd.Series,
    *,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    paths: int = DEFAULT_PATHS,
    loss_limit: float | None = None,
    seed: int = 42,
) -> OutcomeDistribution:
    """Bootstrap forward return distribution via Filtered Historical Simulation.

    Standardizes historical returns by strictly causal conditional volatility (`garch_volatility`
    with EWMA fallback), resamples standardized residuals with replacement across `paths`, scales
    by the 1-step-ahead volatility forecast, and compounds over `horizon_days`.
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    if paths < 1:
        raise ValueError("paths must be >= 1")
    clean = returns.dropna().astype(float)
    if len(clean) < 20:
        return _empty_distribution(horizon_days, loss_limit)

    cond_vol, next_vol = risk.garch_volatility(clean)
    safe_vol = cond_vol.where(cond_vol > 1e-12)
    z = (clean / safe_vol).dropna().to_numpy(dtype=float)
    if len(z) == 0 or next_vol <= 0.0 or not np.isfinite(next_vol):
        return _empty_distribution(horizon_days, loss_limit)

    rng = np.random.default_rng(seed)
    draws = rng.choice(z, size=(paths, horizon_days), replace=True)
    daily_sim = np.clip(draws * next_vol, -0.999999, None)
    terminal = np.prod(1.0 + daily_sim, axis=1) - 1.0

    p01, p05, p25, p50, p75, p95 = (
        float(np.quantile(terminal, q)) for q in (0.01, 0.05, 0.25, 0.50, 0.75, 0.95)
    )
    tail_95 = terminal[terminal <= p05]
    tail_99 = terminal[terminal <= p01]
    es_95 = max(-float(tail_95.mean()), 0.0) if len(tail_95) > 0 else max(-p05, 0.0)
    es_99 = max(-float(tail_99.mean()), 0.0) if len(tail_99) > 0 else max(-p01, 0.0)

    prob_breach: float | None = None
    if loss_limit is not None:
        cutoff = -abs(float(loss_limit))
        prob_breach = float(np.mean(terminal <= cutoff))

    return OutcomeDistribution(
        horizon_days=horizon_days,
        paths=paths,
        prob_positive=float(np.mean(terminal > 0.0)),
        expected_return=float(np.mean(terminal)),
        median_return=p50,
        p05=p05,
        p25=p25,
        p75=p75,
        p95=p95,
        var_95=max(-p05, 0.0),
        var_99=max(-p01, 0.0),
        expected_shortfall_95=es_95,
        expected_shortfall_99=es_99,
        prob_breach_limit=prob_breach,
        loss_limit=loss_limit,
        volatility_forecast=float(next_vol),
    )


def factor_dominance(
    asset_returns: pd.DataFrame,
    *,
    weights: Mapping[str, float] | None = None,
) -> tuple[list[float], float]:
    """Compute PCA variance shares and effective number of independent factors.

    When `weights` is provided, computes eigenvalues of the weighted return covariance matrix
    (`cov(w_i * r_i)`), measuring how many independent bets actually drive portfolio variance
    via the participation ratio `1 / sum(p_i^2)` (Meucci, 2009).
    """
    if asset_returns.empty:
        return [], 0.0
    if weights is not None:
        present = [col for col, w in weights.items() if w != 0.0 and col in asset_returns.columns]
        if not present:
            return [], 0.0
        sub = asset_returns[present].fillna(0.0)
        if len(sub) < 2:
            return [1.0], 1.0
        w_vec = np.array([float(weights[col]) for col in present], dtype=float)
        scaled = sub.to_numpy(dtype=float) * w_vec
        if scaled.shape[1] == 1:
            return [1.0], 1.0
        cov = np.asarray(np.cov(scaled, rowvar=False, ddof=1), dtype=float)
    else:
        sub = asset_returns.fillna(0.0)
        if len(sub) < 2 or sub.shape[1] == 0:
            return [], 0.0
        if sub.shape[1] == 1:
            return [1.0], 1.0
        cov = np.asarray(sub.cov(ddof=1).to_numpy(), dtype=float)

    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(np.asarray(eigvals, dtype=float), 0.0)[::-1]
    total = float(eigvals.sum())
    if total <= 0.0 or not np.isfinite(total):
        return [], 0.0
    shares = eigvals / total
    denom = float(np.sum(shares**2))
    effective_n = float(1.0 / denom) if denom > 0.0 else 0.0
    return [float(s) for s in shares], effective_n


def _portfolio_vol_and_var(
    weights: Mapping[str, float],
    asset_returns: pd.DataFrame,
    *,
    periods_per_year: int = TRADING_DAYS,
) -> tuple[float, float]:
    present = [sym for sym, w in weights.items() if w != 0.0 and sym in asset_returns.columns]
    if not present:
        return 0.0, 0.0
    sub = asset_returns[present].fillna(0.0)
    if len(sub) < 2:
        return 0.0, 0.0
    w = np.array([float(weights[sym]) for sym in present], dtype=float)
    cov = np.asarray(sub.cov(ddof=1).to_numpy(), dtype=float)
    if cov.ndim == 0:
        daily_var = max(float(w[0] ** 2 * float(cov)), 0.0)
    else:
        daily_var = max(float(w @ cov @ w), 0.0)
    daily_vol = float(np.sqrt(daily_var))
    ann_vol = float(daily_vol * np.sqrt(periods_per_year))
    z_99 = float(abs(stats.norm.ppf(0.01)))
    return ann_vol, float(z_99 * daily_vol)


def digital_twin(
    weights: Mapping[str, float],
    asset_returns: pd.DataFrame,
    *,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    paths: int = DEFAULT_PATHS,
    loss_limit: float | None = 0.10,
    etf_holdings: Mapping[str, Mapping[str, float]] | None = None,
    sector_of: Callable[[str], str] | None = None,
    max_single_name: float = 0.15,
    max_sector: float = 0.40,
    seed: int = 42,
    periods_per_year: int = TRADING_DAYS,
) -> DigitalTwinReport:
    """Build a forward-looking risk digital twin and run five standardized what-if scenarios."""
    clean_weights = {str(k).upper(): float(v) for k, v in weights.items() if float(v) != 0.0}
    upper_returns = asset_returns.copy()
    upper_returns.columns = pd.Index([str(c).upper() for c in upper_returns.columns])

    gross = float(sum(abs(v) for v in clean_weights.values()))
    base_annual_vol, base_var_99_1d = _portfolio_vol_and_var(
        clean_weights, upper_returns, periods_per_year=periods_per_year
    )

    present = [sym for sym in clean_weights if sym in upper_returns.columns]
    if present:
        w_series = pd.Series({sym: clean_weights[sym] for sym in present}, dtype=float)
        port_rets = (upper_returns[present].fillna(0.0) @ w_series).astype(float)
    else:
        port_rets = pd.Series(dtype=float)

    distribution = simulate_distribution(
        port_rets,
        horizon_days=horizon_days,
        paths=paths,
        loss_limit=loss_limit,
        seed=seed,
    )
    shares, effective_n = factor_dominance(upper_returns, weights=clean_weights)

    corr_stress = attribution.stress_test(
        clean_weights,
        upper_returns,
        correlation_shock=0.95,
        periods_per_year=periods_per_year,
    )
    largest_symbol, largest_weight = max(
        clean_weights.items(),
        key=lambda kv: abs(kv[1]),
        default=("", 0.0),
    )

    what_ifs: list[WhatIfResult] = [
        WhatIfResult(
            name="volatility_2x",
            description="All asset volatilities double instantaneously.",
            annual_vol=float(2.0 * base_annual_vol),
            var_99_1d=float(2.0 * base_var_99_1d),
            detail=(
                f"Annual vol rises from {base_annual_vol:.2%} to {2.0 * base_annual_vol:.2%}; "
                f"1d 99% VaR rises to {2.0 * base_var_99_1d:.2%}."
            ),
        ),
        WhatIfResult(
            name="correlation_convergence_0.95",
            description="Pairwise correlations converge toward 0.95.",
            annual_vol=float(corr_stress.stressed_annual_vol),
            var_99_1d=float(corr_stress.stressed_var_99_1d),
            detail=(
                f"Diversification collapses; stressed annual vol is "
                f"{corr_stress.stressed_annual_vol:.2%} "
                f"(vs base {base_annual_vol:.2%})."
            ),
        ),
        WhatIfResult(
            name="largest_position_gap_-20pct",
            description=f"Largest position ({largest_symbol or 'none'}) gaps down 20%.",
            portfolio_return=float(largest_weight * -0.20),
            detail=(
                f"{largest_symbol or 'No position'} weight {largest_weight:.1%} gaps -20%, "
                f"portfolio P&L {largest_weight * -0.20:.2%}."
            ),
        ),
        WhatIfResult(
            name="largest_position_gap_-35pct",
            description=f"Largest position ({largest_symbol or 'none'}) gaps down 35%.",
            portfolio_return=float(largest_weight * -0.35),
            detail=(
                f"{largest_symbol or 'No position'} weight {largest_weight:.1%} gaps -35%, "
                f"portfolio P&L {largest_weight * -0.35:.2%}."
            ),
        ),
        WhatIfResult(
            name="broad_market_crash_-20pct",
            description="Uniform -20% drawdown across all invested positions.",
            portfolio_return=float(gross * -0.20),
            detail=f"Gross exposure {gross:.1%} experiences -20% shock ({gross * -0.20:.2%} P&L).",
        ),
    ]

    lookup_sector: Callable[[str], str] = (
        sector_of if sector_of is not None else (lambda _sym: "Unclassified")
    )
    concentration = portfolio_engine.look_through_exposure(
        clean_weights,
        etf_holdings or {},
        lookup_sector,
        max_single_name=max_single_name,
        max_sector=max_sector,
    )

    return DigitalTwinReport(
        weights=clean_weights,
        gross_exposure=gross,
        base_annual_vol=base_annual_vol,
        base_var_99_1d=base_var_99_1d,
        distribution=distribution,
        what_ifs=what_ifs,
        factor_variance_shares=shares,
        effective_num_factors=effective_n,
        single_name_breaches=concentration.single_name_breaches,
        sector_breaches=concentration.sector_breaches,
    )


def marginal_portfolio_impact(
    current_weights: Mapping[str, float],
    instrument: str,
    proposed_weight: float,
    asset_returns: pd.DataFrame,
    *,
    etf_holdings: Mapping[str, Mapping[str, float]] | None = None,
    sector_of: Callable[[str], str] | None = None,
    max_single_name: float = 0.15,
    max_sector: float = 0.40,
    periods_per_year: int = TRADING_DAYS,
) -> PortfolioImpact:
    """Measure marginal risk, exposure, and look-through impact of one proposed weight change."""
    sym = instrument.upper()
    before = {str(k).upper(): float(v) for k, v in current_weights.items() if float(v) != 0.0}
    after = dict(before)
    if float(proposed_weight) == 0.0:
        after.pop(sym, None)
    else:
        after[sym] = float(proposed_weight)

    upper_returns = asset_returns.copy()
    upper_returns.columns = pd.Index([str(c).upper() for c in upper_returns.columns])

    cur_w = float(before.get(sym, 0.0))
    prop_w = float(proposed_weight)
    gross_before = float(sum(abs(v) for v in before.values()))
    gross_after = float(sum(abs(v) for v in after.values()))
    vol_before, var_before = _portfolio_vol_and_var(
        before, upper_returns, periods_per_year=periods_per_year
    )
    vol_after, var_after = _portfolio_vol_and_var(
        after, upper_returns, periods_per_year=periods_per_year
    )

    lookup_sector: Callable[[str], str] = (
        sector_of if sector_of is not None else (lambda _s: "Unclassified")
    )
    concentration = portfolio_engine.look_through_exposure(
        after,
        etf_holdings or {},
        lookup_sector,
        max_single_name=max_single_name,
        max_sector=max_sector,
    )

    return PortfolioImpact(
        instrument=sym,
        current_weight=cur_w,
        proposed_weight=prop_w,
        delta_weight=prop_w - cur_w,
        gross_before=gross_before,
        gross_after=gross_after,
        vol_before=vol_before,
        vol_after=vol_after,
        delta_vol=vol_after - vol_before,
        var_99_1d_before=var_before,
        var_99_1d_after=var_after,
        single_name_breaches=concentration.single_name_breaches,
        sector_breaches=concentration.sector_breaches,
    )


def operational_stress(
    weights: Mapping[str, float],
    asset_returns: pd.DataFrame,
    *,
    spread_bps: float = 5.0,
    delay_days: int = 3,
) -> list[WhatIfResult]:
    """Simulate liquidity-freeze (5x spread) and execution-delay gap stress scenarios."""
    clean = {str(k).upper(): float(v) for k, v in weights.items() if float(v) != 0.0}
    gross = float(sum(abs(v) for v in clean.values()))
    spread_loss = -gross * (5.0 * max(spread_bps, 0.0)) / 10_000.0

    upper = asset_returns.copy()
    upper.columns = pd.Index([str(c).upper() for c in upper.columns])
    present = [sym for sym in clean if sym in upper.columns]
    delay_loss = 0.0
    if present and len(upper) >= max(delay_days, 1):
        w_vec = pd.Series({sym: clean[sym] for sym in present}, dtype=float)
        port = (upper[present].fillna(0.0) @ w_vec).astype(float)
        rolling_delay = (1.0 + port).rolling(max(delay_days, 1)).apply(np.prod, raw=True) - 1.0
        clean_delay = rolling_delay.dropna()
        if not clean_delay.empty:
            delay_loss = float(min(0.0, float(clean_delay.min())))

    return [
        WhatIfResult(
            name="liquidity_freeze_5x_spread",
            description="Bid/ask spreads widen 5x across all positions during liquidation.",
            portfolio_return=float(spread_loss),
            detail=(
                f"Full turnover of {gross:.1%} gross exposure at {5.0 * spread_bps:.1f} bps "
                f"costs {spread_loss:.2%}."
            ),
        ),
        WhatIfResult(
            name=f"execution_delay_{delay_days}d_gap",
            description=f"Orders delayed {delay_days} sessions during worst historical move.",
            portfolio_return=float(delay_loss),
            detail=f"Worst realized {delay_days}-session portfolio move is {delay_loss:.2%}.",
        ),
    ]


class CashFlowPlan(BaseModel, frozen=True):
    """Monte Carlo projection of portfolio equity with contributions, withdrawals, and reserve."""

    months: int
    paths: int
    initial_capital: float
    monthly_contribution: float
    monthly_withdrawal: float
    reserve_ratio: float
    required_reserve_usd: float
    investable_capital_usd: float
    median_terminal: float
    p10_terminal: float
    p90_terminal: float
    prob_depletion: float


def project_cash_flows(
    initial_capital: float,
    annual_return: float,
    annual_vol: float,
    *,
    monthly_contribution: float = 0.0,
    monthly_withdrawal: float = 0.0,
    reserve_ratio: float = 0.10,
    months: int = 36,
    paths: int = 1000,
    seed: int = 42,
) -> CashFlowPlan:
    """Simulate monthly portfolio balances with contributions, withdrawals, and cash reserve."""
    if initial_capital < 0.0 or months < 1 or paths < 1:
        raise ValueError("Invalid initial_capital, months, or paths")
    if not (0.0 <= reserve_ratio < 1.0):
        raise ValueError("reserve_ratio must be in [0, 1)")

    reserve = float(initial_capital * reserve_ratio)
    investable = float(initial_capital - reserve)
    mu_m = float(annual_return / 12.0)
    sigma_m = float(max(annual_vol, 0.0) / np.sqrt(12.0))
    net_flow = float(monthly_contribution - monthly_withdrawal)

    rng = np.random.default_rng(seed)
    bal = np.full(paths, float(initial_capital), dtype=float)
    depleted = np.zeros(paths, dtype=bool)
    for _ in range(months):
        ret = rng.normal(mu_m, sigma_m, size=paths)
        bal = np.maximum(0.0, bal * (1.0 + ret) + net_flow)
        depleted |= bal <= 0.0

    p10, p50, p90 = (float(np.quantile(bal, q)) for q in (0.10, 0.50, 0.90))
    return CashFlowPlan(
        months=months,
        paths=paths,
        initial_capital=float(initial_capital),
        monthly_contribution=float(monthly_contribution),
        monthly_withdrawal=float(monthly_withdrawal),
        reserve_ratio=float(reserve_ratio),
        required_reserve_usd=reserve,
        investable_capital_usd=investable,
        median_terminal=p50,
        p10_terminal=p10,
        p90_terminal=p90,
        prob_depletion=float(np.mean(depleted)),
    )
