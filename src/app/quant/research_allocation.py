"""Constrained research allocator; targets are not orders or permission to trade."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from app.quant.allocation import shrink_covariance


@dataclass(frozen=True)
class Allocation:
    weights: pd.Series
    cash: float
    estimated_cost: float
    turnover: float


def optimize(
    expected: pd.Series,
    returns: pd.DataFrame,
    previous: pd.Series,
    eligible: pd.Series,
    caps: pd.Series,
    *,
    max_turnover: float,
    min_cash: float,
    cost_bps: float,
    risk_aversion: float,
) -> Allocation:
    """Mean-variance with long-only, per-name, cash, eligibility and turnover constraints.

    Returns and expected returns must have the same period. Cash pays no interest.
    Turnover is total absolute weight traded (not half turnover); cash covers its cost.
    Infeasibility raises rather than violating a constraint or producing orders.
    """
    names = expected.index
    if not names.is_unique or len(names) == 0:
        raise ValueError("Expected returns need unique securities")
    if any(not obj.index.equals(names) for obj in (previous, eligible, caps)):
        raise ValueError("Mismatched asset indexes")
    if not returns.columns.equals(names) or len(returns) < 20:
        raise ValueError("Blocked by data: need aligned return history (20 observations minimum)")
    if not pd.api.types.is_bool_dtype(eligible) or eligible.isna().any():
        raise ValueError("Explicit historical eligibility required")
    for data in (expected, previous, caps, returns):
        if not np.isfinite(data.to_numpy(dtype=float)).all():
            raise ValueError("Missing or nonfinite optimizer inputs")
    settings = np.array([max_turnover, min_cash, cost_bps, risk_aversion])
    if (
        not np.isfinite(settings).all()
        or not 0 <= min_cash <= 1
        or not 0 <= max_turnover <= 2
        or not 0 <= cost_bps <= 1000
        or risk_aversion <= 0
        or (previous < 0).any()
        or previous.sum() > 1 + 1e-9
        or not caps.between(0, 1).all()
    ):
        raise ValueError("Invalid cash-account constraints")
    mu = expected.to_numpy(dtype=float)
    prior = previous.to_numpy(dtype=float)
    cap = caps.where(eligible, 0).to_numpy(dtype=float)
    covariance = shrink_covariance(returns)
    n = len(names)
    rate = cost_bps / 10_000
    ident = np.eye(n)
    # Auxiliary trades u >= |w - previous| make all constraints linear.
    matrix = np.vstack(
        [
            np.r_[np.ones(n), np.full(n, rate)],
            np.r_[np.zeros(n), np.ones(n)],
            np.hstack([ident, -ident]),
            np.hstack([-ident, -ident]),
        ]
    )
    upper = np.r_[1 - min_cash, max_turnover, prior, -prior]
    bounds = [(0.0, float(c)) for c in cap] + [(0.0, 1.0)] * n
    feasible = linprog(
        np.r_[np.zeros(n), np.ones(n)],
        A_ub=matrix,
        b_ub=upper,
        bounds=bounds,
        method="highs",
    )
    if not feasible.success:
        raise ValueError("Infeasible eligibility/cash/turnover constraints")

    def objective(x: np.ndarray) -> float:
        w = x[:n]
        return float(risk_aversion * w @ covariance @ w / 2 - mu @ w + rate * x[n:].sum())

    def gradient(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.r_[risk_aversion * covariance @ x[:n] - mu, np.full(n, rate)])

    result = minimize(
        objective,
        feasible.x,
        jac=gradient,
        bounds=bounds,
        method="SLSQP",
        constraints=[
            {"type": "ineq", "fun": lambda x: upper - matrix @ x, "jac": lambda x: -matrix}
        ],
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Constrained optimizer did not converge")
    weights = np.clip(result.x[:n], 0.0, cap)
    turnover = float(np.abs(weights - prior).sum())
    cost = rate * turnover
    cash = 1 - float(weights.sum()) - cost
    if turnover > max_turnover + 1e-8 or cash < min_cash - 1e-8:
        raise ValueError("Optimizer solution violates independent constraint check")
    return Allocation(pd.Series(weights, index=names), cash, cost, turnover)
