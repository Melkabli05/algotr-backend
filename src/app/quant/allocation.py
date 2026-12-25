import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform


def shrink_covariance(returns: pd.DataFrame, intensity: float = 0.2) -> np.ndarray:
    """Shrink sample covariance toward its diagonal variance matrix (no extra deps).

    Reduces estimation error and stabilizes matrix conditioning when N/T grows.
    """
    sample = np.asarray(returns.cov(ddof=1).to_numpy(), dtype=float)
    if sample.ndim != 2 or sample.shape[0] == 0:
        return np.zeros((0, 0), dtype=float)
    alpha = float(np.clip(intensity, 0.0, 1.0))
    target = np.diag(np.diag(sample))
    shrunk = (1.0 - alpha) * sample + alpha * target
    return np.asarray(0.5 * (shrunk + shrunk.T), dtype=float)


def _cluster_variance(covariance: np.ndarray, items: list[int]) -> float:
    sub = covariance[np.ix_(items, items)]
    diag = np.maximum(np.diag(sub), 1e-12)
    inv_var = 1.0 / diag
    w = inv_var / inv_var.sum()
    return float(w @ sub @ w)


def hierarchical_risk_parity(covariance: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity (López de Prado, 2016) long-only weights summing to 1.

    Avoids inverting the covariance matrix via correlation-distance single-linkage clustering
    and recursive bisection by inverse cluster variance.
    """
    cov = np.asarray(covariance, dtype=float)
    n = cov.shape[0]
    if n == 0:
        return np.array([], dtype=float)
    if n == 1:
        return np.ones(1, dtype=float)
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(std, std)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    order = leaves_list(linkage(squareform(dist, checks=False), method="single")).tolist()
    weights = np.ones(n, dtype=float)
    clusters: list[list[int]] = [order]
    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            var_left = _cluster_variance(cov, left)
            var_right = _cluster_variance(cov, right)
            total = var_left + var_right
            alpha = 0.5 if total <= 0.0 else 1.0 - var_left / total
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            next_clusters.extend([left, right])
        clusters = next_clusters
    return np.asarray(weights / weights.sum(), dtype=float)


def equal_risk(covariance: np.ndarray) -> np.ndarray:
    """Long-only weights summing to 1 whose contributions to portfolio risk are all equal.

    Spinu's convex form (2013): minimise half the portfolio variance minus the mean log weight;
    the minimiser, scaled to sum to 1, is the equal risk contribution portfolio. Correlation
    counts, so two strategies that move together share one risk budget.
    """
    count = len(covariance)
    if count == 0:
        return np.array([], dtype=float)
    if count == 1:
        return np.ones(1)
    cov = np.asarray(covariance, dtype=float)
    diag = np.diag(cov)
    scale = float(np.mean(np.maximum(diag, 0.0)))
    if not np.isfinite(scale) or scale <= 0.0:
        return np.full(count, 1.0 / count)
    # Regularize slightly toward diagonal to ensure strict positive-definiteness.
    sigma = cov / scale
    eps = 1e-6
    sigma = 0.5 * (sigma + sigma.T) + eps * np.eye(count)

    def objective(w: np.ndarray) -> float:
        return float(0.5 * w @ sigma @ w - np.log(w).sum() / count)

    def gradient(w: np.ndarray) -> np.ndarray:
        return np.asarray(sigma @ w - 1 / (count * w))

    safe_diag = np.maximum(np.diag(sigma), eps)
    start = 1.0 / np.sqrt(safe_diag)
    start = start / start.sum()
    found = minimize(
        objective,
        start,
        jac=gradient,
        bounds=[(1e-9, None)] * count,
        method="L-BFGS-B",
    )
    if not found.success or not np.all(np.isfinite(found.x)) or float(np.sum(found.x)) <= 0.0:
        return np.asarray(start, dtype=float)
    weights = np.asarray(found.x, dtype=float)
    return np.asarray(weights / weights.sum())


def risk_contributions(weights: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Each weight's share of the portfolio variance."""
    marginal = covariance @ weights
    return np.asarray(weights * marginal / (weights @ marginal))
