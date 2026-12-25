"""Strategy DNA fingerprinting and behavioral clone/similarity detection.

Profiles each strategy by its realized risk/return signature, turnover, average holding period,
benchmark beta, and regime-conditioned Sharpe ratios, then detects pairs that behave nearly
identically despite having different names or implementations.
"""

from collections.abc import Mapping

import empyrical
import numpy as np
import pandas as pd
from pydantic import BaseModel

TRADING_DAYS = 252


class StrategyDNA(BaseModel, frozen=True):
    """Behavioral fingerprint of a systematic or ML trading strategy."""

    name: str
    annual_return: float
    annual_vol: float
    sharpe: float
    max_drawdown: float
    avg_holding_days: float
    annual_turnover: float
    benchmark_beta: float
    regime_sharpes: dict[str, float]
    observations: int


class SimilarityPair(BaseModel, frozen=True):
    """Pairwise behavioral similarity assessment between two strategies."""

    strategy_a: str
    strategy_b: str
    return_corr: float
    drawdown_overlap: float
    regime_similarity: float
    composite_similarity: float
    is_clone: bool


def _drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns.fillna(0.0)).cumprod()
    peak = wealth.cummax()
    return (wealth / peak) - 1.0


def _avg_holding_days(weights: pd.DataFrame) -> float:
    if weights.empty:
        return 0.0
    active = (weights.abs() > 1e-9).astype(int)
    spells: list[int] = []
    for col in active.columns:
        run = 0
        for val in active[col].to_numpy():
            if val == 1:
                run += 1
            elif run > 0:
                spells.append(run)
                run = 0
        if run > 0:
            spells.append(run)
    return float(np.mean(spells)) if spells else 0.0


def extract_dna(
    name: str,
    returns: pd.Series,
    *,
    weights: pd.DataFrame | None = None,
    benchmark_returns: pd.Series | None = None,
    regimes: pd.Series | None = None,
    periods_per_year: int = TRADING_DAYS,
) -> StrategyDNA:
    """Compute a behavioral `StrategyDNA` profile from net daily returns."""
    clean = returns.dropna().astype(float)
    n = len(clean)
    if n < 2:
        return StrategyDNA(
            name=name,
            annual_return=0.0,
            annual_vol=0.0,
            sharpe=0.0,
            max_drawdown=0.0,
            avg_holding_days=0.0,
            annual_turnover=0.0,
            benchmark_beta=0.0,
            regime_sharpes={},
            observations=n,
        )

    ann_ret = float(empyrical.cagr(clean, annualization=periods_per_year))
    ann_vol = float(clean.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = (
        float(empyrical.sharpe_ratio(clean, annualization=periods_per_year))
        if float(clean.std(ddof=1)) > 1e-12
        else 0.0
    )
    dd = abs(float(empyrical.max_drawdown(clean)))

    ann_turnover = 0.0
    holding_days = 0.0
    if weights is not None and not weights.empty:
        aligned_w = weights.reindex(clean.index).fillna(0.0)
        ann_turnover = float(
            aligned_w.diff().abs().sum(axis=1).fillna(0.0).mean() * periods_per_year
        )
        holding_days = _avg_holding_days(aligned_w)

    beta = 0.0
    if benchmark_returns is not None and not benchmark_returns.empty:
        paired = pd.concat(
            [clean.rename("s"), benchmark_returns.astype(float).rename("b")],
            axis=1,
            join="inner",
        ).dropna()
        if len(paired) >= 2:
            b_var = float(np.var(paired["b"].to_numpy(dtype=float), ddof=1))
            if b_var > 1e-12:
                cov = float(
                    np.cov(
                        paired["s"].to_numpy(dtype=float),
                        paired["b"].to_numpy(dtype=float),
                        ddof=1,
                    )[0, 1]
                )
                beta = cov / b_var

    regime_sharpes: dict[str, float] = {}
    if regimes is not None and not regimes.empty:
        paired_r = pd.concat(
            [clean.rename("r"), regimes.astype(str).rename("reg")],
            axis=1,
            join="inner",
        ).dropna()
        for label, grp in sorted(paired_r.groupby("reg")):
            if len(grp) >= 2:
                std = float(grp["r"].std(ddof=1))
                rs = (
                    float(grp["r"].mean() / std * np.sqrt(periods_per_year)) if std > 1e-12 else 0.0
                )
                regime_sharpes[str(label)] = rs if np.isfinite(rs) else 0.0

    return StrategyDNA(
        name=name,
        annual_return=ann_ret if np.isfinite(ann_ret) else 0.0,
        annual_vol=ann_vol if np.isfinite(ann_vol) else 0.0,
        sharpe=sharpe if np.isfinite(sharpe) else 0.0,
        max_drawdown=dd if np.isfinite(dd) else 0.0,
        avg_holding_days=holding_days,
        annual_turnover=ann_turnover,
        benchmark_beta=beta if np.isfinite(beta) else 0.0,
        regime_sharpes=regime_sharpes,
        observations=n,
    )


def _cosine_similarity(vec_a: Mapping[str, float], vec_b: Mapping[str, float]) -> float:
    keys = sorted(set(vec_a) | set(vec_b))
    if not keys:
        return 0.0
    a = np.array([float(vec_a.get(k, 0.0)) for k in keys], dtype=float)
    b = np.array([float(vec_b.get(k, 0.0)) for k in keys], dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def detect_clones(
    strategy_returns: pd.DataFrame,
    *,
    dnas: Mapping[str, StrategyDNA] | None = None,
    clone_threshold: float = 0.85,
) -> list[SimilarityPair]:
    """Compare every strategy pair for return, drawdown, and regime-behavior cloning."""
    cols = [str(c) for c in strategy_returns.columns]
    if len(cols) < 2:
        return []

    pairs: list[SimilarityPair] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a_name, b_name = cols[i], cols[j]
            aligned = pd.concat(
                [
                    strategy_returns[a_name].astype(float).rename("a"),
                    strategy_returns[b_name].astype(float).rename("b"),
                ],
                axis=1,
                join="inner",
            ).dropna()
            if len(aligned) < 5:
                continue
            sa_arr = aligned["a"]
            sb_arr = aligned["b"]
            if float(sa_arr.std(ddof=1)) > 1e-12 and float(sb_arr.std(ddof=1)) > 1e-12:
                ret_corr = float(sa_arr.corr(sb_arr))
                ret_corr = 0.0 if not np.isfinite(ret_corr) else ret_corr
            else:
                ret_corr = 0.0

            dd_a = _drawdown_series(sa_arr) < -0.005
            dd_b = _drawdown_series(sb_arr) < -0.005
            union = int((dd_a | dd_b).sum())
            dd_overlap = float((dd_a & dd_b).sum() / union) if union > 0 else 0.0

            if dnas is not None and a_name in dnas and b_name in dnas:
                reg_sim = _cosine_similarity(
                    dnas[a_name].regime_sharpes, dnas[b_name].regime_sharpes
                )
                composite = float(
                    0.55 * max(ret_corr, 0.0) + 0.25 * dd_overlap + 0.20 * max(reg_sim, 0.0)
                )
            else:
                reg_sim = 0.0
                composite = float(0.70 * max(ret_corr, 0.0) + 0.30 * dd_overlap)

            composite = float(np.clip(composite, 0.0, 1.0))
            pairs.append(
                SimilarityPair(
                    strategy_a=a_name,
                    strategy_b=b_name,
                    return_corr=ret_corr,
                    drawdown_overlap=dd_overlap,
                    regime_similarity=reg_sim,
                    composite_similarity=composite,
                    is_clone=(composite >= clone_threshold),
                )
            )

    pairs.sort(key=lambda item: item.composite_similarity, reverse=True)
    return pairs
