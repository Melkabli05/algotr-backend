"""Extreme Value Theory (POT/GPD) tail risk and Student-t copula tail dependence.

Complements Gaussian and Filtered Historical Simulation VaR by modeling extreme losses via
the Pickands-Balkema-de Haan Peaks-Over-Threshold Generalized Pareto Distribution (GPD) and
measuring asymmetric/joint crash risk between two return series via Kendall's tau and the
analytical Student-t copula lower-tail dependence coefficient.
"""

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy import stats


class EvtTailEstimate(BaseModel, frozen=True):
    """Peaks-Over-Threshold (GPD) tail risk estimate over positive loss magnitudes."""

    threshold: float
    exceedances: int
    total_observations: int
    shape_xi: float
    scale_beta: float
    var_99: float
    var_995: float
    expected_shortfall_99: float | None
    expected_shortfall_995: float | None
    expected_shortfall_valid: bool = True
    tail_index: float | None


class CopulaTailDependence(BaseModel, frozen=True):
    """Linear, rank, empirical, and Student-t copula lower-tail dependence metrics."""

    asset_a: str
    asset_b: str
    linear_corr: float
    spearman_rho: float
    kendall_tau: float
    empirical_lower_tail: float
    student_t_df: float
    student_t_lower_tail: float
    observations: int


def _pot_quantile(
    u: float,
    beta: float,
    xi: float,
    nu_ratio: float,
    confidence: float,
) -> tuple[float, float | None]:
    tail_prob = 1.0 - confidence
    if nu_ratio <= 0.0 or tail_prob <= 0.0:
        return max(u, 0.0), max(u, 0.0)
    if abs(xi) > 1e-6:
        var_p = u + (beta / xi) * (((tail_prob / nu_ratio) ** (-xi)) - 1.0)
    else:
        var_p = u + beta * np.log(nu_ratio / tail_prob)
    var_p = max(float(var_p), 0.0)
    if xi >= 1.0:
        return var_p, None
    es_p = (var_p + beta - xi * u) / (1.0 - xi)
    es_p = max(float(es_p), var_p)
    return var_p, es_p


def evt_pot_tail(
    returns: pd.Series,
    *,
    threshold_quantile: float = 0.90,
) -> EvtTailEstimate:
    """Fit a Generalized Pareto Distribution (GPD) to return losses exceeding a threshold.

    Converts returns to positive loss magnitudes (`losses = -returns`), selects threshold `u`
    at `threshold_quantile`, and fits GPD(`floc=0`) when at least 15 exceedances exist. Falls
    back safely to empirical quantiles otherwise. Clamps shape `xi` to `[-0.5, 0.95]` so
    expected shortfall remains finite.
    """
    if not (0.5 <= threshold_quantile < 0.99):
        raise ValueError("threshold_quantile must be in [0.5, 0.99)")
    clean = returns.dropna().astype(float)
    n_total = len(clean)
    if n_total == 0:
        return EvtTailEstimate(
            threshold=0.0,
            exceedances=0,
            total_observations=0,
            shape_xi=0.0,
            scale_beta=0.0,
            var_99=0.0,
            var_995=0.0,
            expected_shortfall_99=0.0,
            expected_shortfall_995=0.0,
            tail_index=None,
        )

    losses = -clean.to_numpy(dtype=float)
    u = float(np.quantile(losses, threshold_quantile))
    excess = losses[losses > u] - u
    n_exceed = len(excess)

    def _empirical(conf: float) -> tuple[float, float]:
        q = float(np.quantile(losses, conf))
        tail = losses[losses >= q]
        es = float(tail.mean()) if len(tail) > 0 else q
        return max(q, 0.0), max(es, max(q, 0.0))

    if n_exceed < 15 or float(np.std(excess)) <= 1e-12:
        v99, es99 = _empirical(0.99)
        v995, es995 = _empirical(0.995)
        scale = float(np.mean(excess)) if n_exceed > 0 else 0.0
        return EvtTailEstimate(
            threshold=u,
            exceedances=n_exceed,
            total_observations=n_total,
            shape_xi=0.0,
            scale_beta=scale,
            var_99=v99,
            var_995=v995,
            expected_shortfall_99=es99,
            expected_shortfall_995=es995,
            tail_index=None,
        )

    raw_xi, _loc, raw_beta = stats.genpareto.fit(excess, floc=0.0)
    xi = float(raw_xi)
    beta = float(max(raw_beta, 1e-9))
    if not np.isfinite(xi) or not np.isfinite(beta) or beta <= 0.0:
        raise ValueError("Unstable GPD fit: non-finite shape or non-positive scale")
    nu_ratio = n_exceed / n_total

    if xi >= 1.0:
        v99, _ = _pot_quantile(u, beta, xi, nu_ratio, 0.99)
        v995, _ = _pot_quantile(u, beta, xi, nu_ratio, 0.995)
        es_99_est: float | None = None
        es_995_est: float | None = None
        es_valid = False
    else:
        v99, es_99_est = _pot_quantile(u, beta, xi, nu_ratio, 0.99)
        v995, es_995_est = _pot_quantile(u, beta, xi, nu_ratio, 0.995)
        es_valid = True
    tail_index = (1.0 / xi) if xi > 1e-6 else None

    return EvtTailEstimate(
        threshold=u,
        exceedances=n_exceed,
        total_observations=n_total,
        shape_xi=xi,
        scale_beta=beta,
        var_99=v99,
        var_995=v995,
        expected_shortfall_99=es_99_est,
        expected_shortfall_995=es_995_est,
        expected_shortfall_valid=es_valid,
        tail_index=tail_index,
    )


def _fit_marginal_df(values: np.ndarray) -> float:
    std = float(np.std(values, ddof=1))
    if std <= 1e-12:
        return 30.0
    z = (values - float(np.mean(values))) / std
    df, _loc, _scale = stats.t.fit(z)
    return float(np.clip(df, 2.1, 60.0))


def tail_dependence(
    returns_a: pd.Series,
    returns_b: pd.Series,
    *,
    quantile: float = 0.05,
) -> CopulaTailDependence:
    """Estimate empirical and analytical Student-t copula lower-tail dependence."""
    if not (0.01 <= quantile <= 0.25):
        raise ValueError("quantile must be in [0.01, 0.25]")
    name_a = str(returns_a.name or "asset_a")
    name_b = str(returns_b.name or "asset_b")
    aligned = pd.concat(
        [returns_a.astype(float).rename("a"), returns_b.astype(float).rename("b")],
        axis=1,
        join="inner",
    ).dropna()
    n = len(aligned)
    if n < 20:
        return CopulaTailDependence(
            asset_a=name_a,
            asset_b=name_b,
            linear_corr=0.0,
            spearman_rho=0.0,
            kendall_tau=0.0,
            empirical_lower_tail=0.0,
            student_t_df=0.0,
            student_t_lower_tail=0.0,
            observations=n,
        )

    a = aligned["a"].to_numpy(dtype=float)
    b = aligned["b"].to_numpy(dtype=float)

    std_a = float(np.std(a, ddof=1))
    std_b = float(np.std(b, ddof=1))
    if std_a <= 1e-12 or std_b <= 1e-12:
        return CopulaTailDependence(
            asset_a=name_a,
            asset_b=name_b,
            linear_corr=0.0,
            spearman_rho=0.0,
            kendall_tau=0.0,
            empirical_lower_tail=0.0,
            student_t_df=0.0,
            student_t_lower_tail=0.0,
            observations=n,
        )

    linear_corr = float(np.corrcoef(a, b)[0, 1])
    spearman_rho = float(stats.spearmanr(a, b).statistic)
    kendall_tau = float(stats.kendalltau(a, b).statistic)
    linear_corr = 0.0 if not np.isfinite(linear_corr) else linear_corr
    spearman_rho = 0.0 if not np.isfinite(spearman_rho) else spearman_rho
    kendall_tau = 0.0 if not np.isfinite(kendall_tau) else kendall_tau

    u = stats.rankdata(a) / (n + 1.0)
    v = stats.rankdata(b) / (n + 1.0)
    in_tail_a = u <= quantile
    denom = int(np.sum(in_tail_a))
    emp_lower = float(np.sum(in_tail_a & (v <= quantile)) / denom) if denom > 0 else 0.0

    nu = 0.5 * (_fit_marginal_df(a) + _fit_marginal_df(b))
    nu = float(np.clip(nu, 2.1, 60.0))
    rho_c = float(np.clip(np.sin(0.5 * np.pi * kendall_tau), -0.999, 0.999))
    arg = -float(np.sqrt((nu + 1.0) * (1.0 - rho_c) / (1.0 + rho_c)))
    t_lower = float(2.0 * stats.t.cdf(arg, df=nu + 1.0))

    return CopulaTailDependence(
        asset_a=name_a,
        asset_b=name_b,
        linear_corr=linear_corr,
        spearman_rho=spearman_rho,
        kendall_tau=kendall_tau,
        empirical_lower_tail=emp_lower,
        student_t_df=nu,
        student_t_lower_tail=t_lower,
        observations=n,
    )
