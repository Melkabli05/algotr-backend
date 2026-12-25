"""Pure, strictly causal cross-sectional Alpha Research Engine.

Evaluates candidate trading signals on forward returns using Spearman Rank IC, ICIR,
t-statistics, multi-horizon decay curves, quantile spreads with turnover, regime-conditional
IC, factor correlation matrices, and cross-sectional orthogonalization.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy import stats


class ICSummary(BaseModel, frozen=True):
    """Summary statistics for a series of cross-sectional rank information coefficients."""

    mean_ic: float
    std_ic: float
    icir: float
    t_stat: float
    hit_rate: float
    observations: int


class QuantileReport(BaseModel, frozen=True):
    """Top-vs-bottom quantile forward return spread and membership turnover."""

    horizon: int
    quantiles: int
    top_mean: float
    bottom_mean: float
    spread: float
    top_turnover: float
    observations: int


class AlphaReport(BaseModel, frozen=True):
    """Complete evaluation report for a candidate alpha signal."""

    name: str
    decay: dict[int, ICSummary]
    quantiles: QuantileReport
    by_regime: dict[str, ICSummary]
    incremental_ic: ICSummary | None


def forward_returns(closes: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Simple forward returns over `horizon` sessions: close[t + horizon] / close[t] - 1."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    return closes.shift(-horizon) / closes - 1.0


def rank_ic(
    signal: pd.DataFrame,
    fwd_returns: pd.DataFrame,
    min_assets: int = 3,
) -> pd.Series:
    """Per-date cross-sectional Spearman rank correlation on common non-null assets."""
    dates = signal.index.intersection(fwd_returns.index)
    cols = signal.columns.intersection(fwd_returns.columns)
    if len(dates) == 0 or len(cols) < min_assets:
        return pd.Series(dtype=float)
    sig_aligned = signal.loc[dates, cols]
    ret_aligned = fwd_returns.loc[dates, cols]
    valid = sig_aligned.notna() & ret_aligned.notna()
    values: dict[object, float] = {}
    for dt in dates:
        mask = valid.loc[dt]
        if int(mask.sum()) < min_assets:
            continue
        x = sig_aligned.loc[dt, mask].to_numpy(dtype=float)
        y = ret_aligned.loc[dt, mask].to_numpy(dtype=float)
        if np.std(x) <= 0.0 or np.std(y) <= 0.0:
            continue
        corr = float(stats.spearmanr(x, y).statistic)
        if np.isfinite(corr):
            values[dt] = corr
    return pd.Series(values, dtype=float)


def ic_summary(ic: pd.Series) -> ICSummary:
    """Compute mean IC, std IC, ICIR, t-stat, hit rate, and count for an IC series."""
    clean = ic.dropna().astype(float)
    n = len(clean)
    if n == 0:
        return ICSummary(
            mean_ic=0.0,
            std_ic=0.0,
            icir=0.0,
            t_stat=0.0,
            hit_rate=0.0,
            observations=0,
        )
    mean_ic = float(clean.mean())
    hit_rate = float((clean > 0.0).mean())
    if n < 2:
        return ICSummary(
            mean_ic=mean_ic,
            std_ic=0.0,
            icir=0.0,
            t_stat=0.0,
            hit_rate=hit_rate,
            observations=n,
        )
    std_ic = float(clean.std(ddof=1))
    icir = mean_ic / std_ic if std_ic > 0.0 else 0.0
    # Daily IC observations are serially dependent, especially for overlapping horizons.
    centered = clean.to_numpy(dtype=float) - mean_ic
    variance = float(np.dot(centered, centered) / n)
    bandwidth = min(n - 1, max(1, int(4 * (n / 100) ** (2 / 9))))
    long_run_ratio = 1.0
    if variance > 1e-18:
        for lag in range(1, bandwidth + 1):
            rho = float(np.dot(centered[lag:], centered[:-lag]) / ((n - lag) * variance))
            long_run_ratio += 2.0 * (1.0 - lag / (bandwidth + 1.0)) * rho
    effective_n = float(np.clip(n / max(long_run_ratio, 1.0), 2.0, n))
    t_stat = float(icir * np.sqrt(effective_n))
    return ICSummary(
        mean_ic=mean_ic,
        std_ic=std_ic,
        icir=icir,
        t_stat=t_stat,
        hit_rate=hit_rate,
        observations=n,
    )


def signal_decay(
    signal: pd.DataFrame,
    closes: pd.DataFrame,
    horizons: Sequence[int] = (1, 5, 21, 63),
    min_assets: int = 3,
) -> dict[int, ICSummary]:
    """Evaluate Rank IC summary across multiple forward return horizons."""
    return {
        horizon: ic_summary(rank_ic(signal, forward_returns(closes, horizon), min_assets))
        for horizon in horizons
    }


def quantile_spread(
    signal: pd.DataFrame,
    closes: pd.DataFrame,
    horizon: int = 21,
    quantiles: int = 5,
) -> QuantileReport:
    """Top-vs-bottom quantile forward return spread and mean one-way top-bucket turnover."""
    if quantiles < 2:
        raise ValueError("quantiles must be at least 2")
    fwd = forward_returns(closes, horizon)
    dates = signal.index.intersection(fwd.index)
    cols = signal.columns.intersection(fwd.columns)
    top_returns: list[float] = []
    bottom_returns: list[float] = []
    turnovers: list[float] = []
    prev_weights: pd.Series | None = None

    for dt in dates:
        s_row = signal.loc[dt, cols]
        r_row = fwd.loc[dt, cols]
        valid = s_row.notna() & r_row.notna()
        count = int(valid.sum())
        if count < quantiles:
            continue
        s_valid = s_row[valid].astype(float)
        r_valid = r_row[valid].astype(float)
        pct_rank = s_valid.rank(method="first", pct=True)
        bucket = np.ceil(pct_rank * quantiles).clip(1, quantiles).astype(int)
        top_mask = bucket == quantiles
        bottom_mask = bucket == 1
        if not top_mask.any() or not bottom_mask.any():
            continue
        top_returns.append(float(r_valid[top_mask].mean()))
        bottom_returns.append(float(r_valid[bottom_mask].mean()))

        top_names = top_mask[top_mask].index
        weights = pd.Series(0.0, index=cols, dtype=float)
        weights.loc[top_names] = 1.0 / len(top_names)
        if prev_weights is not None:
            turnovers.append(float(0.5 * (weights - prev_weights).abs().sum()))
        prev_weights = weights

    if not top_returns:
        return QuantileReport(
            horizon=horizon,
            quantiles=quantiles,
            top_mean=0.0,
            bottom_mean=0.0,
            spread=0.0,
            top_turnover=0.0,
            observations=0,
        )
    top_mean = float(np.mean(top_returns))
    bottom_mean = float(np.mean(bottom_returns))
    return QuantileReport(
        horizon=horizon,
        quantiles=quantiles,
        top_mean=top_mean,
        bottom_mean=bottom_mean,
        spread=top_mean - bottom_mean,
        top_turnover=float(np.mean(turnovers)) if turnovers else 0.0,
        observations=len(top_returns),
    )


def regime_ic(
    signal: pd.DataFrame,
    closes: pd.DataFrame,
    regimes: pd.Series,
    horizon: int = 21,
    min_assets: int = 3,
) -> dict[str, ICSummary]:
    """Group daily cross-sectional Rank IC by aligned market regime labels."""
    ic = rank_ic(signal, forward_returns(closes, horizon), min_assets=min_assets)
    if ic.empty:
        return {}
    labels = regimes.reindex(ic.index).dropna()
    common = ic.index.intersection(labels.index)
    if len(common) == 0:
        return {}
    grouped = ic.loc[common].groupby(labels.loc[common].astype(str))
    return {str(label): ic_summary(series) for label, series in sorted(grouped)}


def factor_correlation(
    signals: Mapping[str, pd.DataFrame],
    min_assets: int = 3,
) -> pd.DataFrame:
    """Symmetric K x K matrix of mean daily cross-sectional Spearman rank correlations."""
    names = list(signals.keys())
    matrix = pd.DataFrame(np.nan, index=names, columns=names, dtype=float)
    for i, name_a in enumerate(names):
        matrix.iloc[i, i] = 1.0
        for j in range(i + 1, len(names)):
            name_b = names[j]
            ic = rank_ic(signals[name_a], signals[name_b], min_assets=min_assets)
            mean_corr = float(ic.mean()) if not ic.empty else float("nan")
            matrix.iloc[i, j] = mean_corr
            matrix.iloc[j, i] = mean_corr
    return matrix


def orthogonalize(
    candidate: pd.DataFrame,
    existing: Mapping[str, pd.DataFrame],
    min_assets: int = 4,
) -> pd.DataFrame:
    """Strictly causal cross-sectional OLS residuals of `candidate` on `existing` signals."""
    if not existing:
        return candidate.copy()
    factor_names = list(existing.keys())
    dates = candidate.index
    cols = candidate.columns
    for frame in existing.values():
        dates = dates.intersection(frame.index)
        cols = cols.intersection(frame.columns)
    residuals = pd.DataFrame(np.nan, index=dates, columns=cols, dtype=float)
    needed = max(min_assets, len(factor_names) + 2)

    for dt in dates:
        y_row = candidate.loc[dt, cols]
        valid = y_row.notna()
        for name in factor_names:
            valid = valid & existing[name].loc[dt, cols].notna()
        if int(valid.sum()) < needed:
            continue
        valid_cols = cols[valid.to_numpy(dtype=bool)]
        y = y_row.loc[valid_cols].to_numpy(dtype=float)
        design_cols = [np.ones(len(y), dtype=float)]
        for name in factor_names:
            design_cols.append(existing[name].loc[dt, valid_cols].to_numpy(dtype=float))
        x = np.column_stack(design_cols)
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ beta
        if np.all(np.isfinite(resid)):
            residuals.loc[dt, valid_cols] = resid
    return residuals


def evaluate_signal(
    name: str,
    signal: pd.DataFrame,
    closes: pd.DataFrame,
    *,
    horizons: Sequence[int] = (1, 5, 21, 63),
    primary_horizon: int = 21,
    quantiles: int = 5,
    regimes: pd.Series | None = None,
    existing: Mapping[str, pd.DataFrame] | None = None,
    min_assets: int = 3,
) -> AlphaReport:
    """Run the full alpha research scorecard on one candidate cross-sectional signal."""
    decay = signal_decay(signal, closes, horizons=horizons, min_assets=min_assets)
    q_report = quantile_spread(signal, closes, horizon=primary_horizon, quantiles=quantiles)
    by_regime = (
        regime_ic(signal, closes, regimes, horizon=primary_horizon, min_assets=min_assets)
        if regimes is not None
        else {}
    )
    incremental: ICSummary | None = None
    if existing:
        resid = orthogonalize(signal, existing, min_assets=max(min_assets, len(existing) + 2))
        incremental = ic_summary(
            rank_ic(resid, forward_returns(closes, primary_horizon), min_assets=min_assets)
        )
    return AlphaReport(
        name=name,
        decay=decay,
        quantiles=q_report,
        by_regime=by_regime,
        incremental_ic=incremental,
    )
