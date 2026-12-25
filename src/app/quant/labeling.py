"""Triple-barrier event labeling and L2-regularized meta-labeling filter.

Implements the labeling framework of López de Prado (2018, Ch. 3 & Ch. 10) using only NumPy,
Pandas, and SciPy (`L-BFGS-B`) with zero extra ML dependencies and strict causal volatility
estimation so training targets and feature normalization never leak future observations.
"""

from typing import Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import optimize, special


class TripleBarrierConfig(BaseModel, frozen=True):
    """Parameters defining dynamic volatility-scaled profit-take, stop-loss, and time barriers."""

    horizon_days: int = Field(default=10, ge=1)
    pt_mult: float = Field(default=2.0, gt=0.0)
    sl_mult: float = Field(default=2.0, gt=0.0)
    vol_window: int = Field(default=20, ge=2)
    min_vol: float = Field(default=1e-6, gt=0.0)


def triple_barrier_labels(
    closes: pd.Series,
    config: TripleBarrierConfig | None = None,
) -> pd.DataFrame:
    """Assign triple-barrier labels (+1 profit-take, -1 stop-loss, 0 time-out) from closes.

    At bar `t`, barrier widths are derived solely from trailing volatility ending at `t`:
    `trgt = max(rolling_std_t, min_vol) * sqrt(horizon_days)`.
    Upper barrier is `price_t * (1 + pt_mult * trgt)`, lower barrier is
    `price_t * (1 - sl_mult * trgt)`. Trailing bars whose vertical barrier extends past the end
    of the series without hitting a price barrier receive `label = NaN`.
    """
    cfg = config or TripleBarrierConfig()
    clean = closes.astype(float)
    n = len(clean)
    index = clean.index
    if n == 0:
        return pd.DataFrame(columns=["label", "event_return", "exit_date", "barrier"])

    returns = clean.pct_change()
    daily_vol = returns.rolling(cfg.vol_window).std(ddof=1).to_numpy(dtype=float)
    prices = clean.to_numpy(dtype=float)
    scale = float(np.sqrt(cfg.horizon_days))

    labels = np.full(n, np.nan, dtype=float)
    event_returns = np.full(n, np.nan, dtype=float)
    exit_dates: list[object] = [None] * n
    barriers: list[str] = ["none"] * n

    for t in range(n):
        entry = prices[t]
        vol = daily_vol[t]
        if not np.isfinite(entry) or entry <= 0.0 or not np.isfinite(vol):
            continue
        trgt = max(vol, cfg.min_vol) * scale
        pt_ret = cfg.pt_mult * trgt
        sl_ret = -cfg.sl_mult * trgt
        last = min(t + cfg.horizon_days, n - 1)

        hit = False
        for k in range(t + 1, last + 1):
            px = prices[k]
            if not np.isfinite(px):
                continue
            ret = (px / entry) - 1.0
            if ret >= pt_ret:
                labels[t] = 1.0
                event_returns[t] = ret
                exit_dates[t] = index[k]
                barriers[t] = "profit_take"
                hit = True
                break
            if ret <= sl_ret:
                labels[t] = -1.0
                event_returns[t] = ret
                exit_dates[t] = index[k]
                barriers[t] = "stop_loss"
                hit = True
                break

        if not hit and (t + cfg.horizon_days) < n:
            end_px = prices[t + cfg.horizon_days]
            if np.isfinite(end_px):
                labels[t] = 0.0
                event_returns[t] = (end_px / entry) - 1.0
                exit_dates[t] = index[t + cfg.horizon_days]
                barriers[t] = "time"

    return pd.DataFrame(
        {
            "label": labels,
            "event_return": event_returns,
            "exit_date": exit_dates,
            "barrier": barriers,
        },
        index=index,
    )


def meta_label_targets(primary_side: pd.Series, barrier_returns: pd.Series) -> pd.Series:
    """Create binary meta-labels (1 if primary signal direction had positive event return, else 0).

    Rows where `primary_side == 0` or either series is non-finite are omitted so the meta-model
    learns strictly on candidate trades emitted by the primary strategy.
    """
    aligned = pd.concat(
        [primary_side.astype(float).rename("side"), barrier_returns.astype(float).rename("ret")],
        axis=1,
        join="inner",
    ).dropna()
    active = aligned[aligned["side"] != 0.0]
    pnl = active["side"] * active["ret"]
    return (pnl > 0.0).astype(int).rename("meta_label")


class MetaLabelFilter:
    """L2-regularized logistic regression meta-filter fitted with training-only standardization."""

    def __init__(self, *, l2: float = 1.0) -> None:
        if l2 < 0.0:
            raise ValueError("l2 must be >= 0")
        self.l2 = float(l2)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.constant_prob_: float | None = None

    @staticmethod
    def _to_matrix(features: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = (
            features.to_numpy(dtype=float)
            if isinstance(features, pd.DataFrame)
            else np.asarray(features, dtype=float)
        )
        if arr.ndim == 1:
            return arr.reshape(-1, 1)
        return arr

    def fit(
        self,
        features: pd.DataFrame | np.ndarray,
        targets: pd.Series | np.ndarray,
    ) -> Self:
        """Fit binary logistic meta-model on training rows only."""
        x = self._to_matrix(features)
        y = np.asarray(targets, dtype=float).ravel()
        if x.shape[0] != y.shape[0]:
            raise ValueError("features and targets must have the same number of rows")
        mask = np.all(np.isfinite(x), axis=1) & np.isfinite(y)
        x = x[mask]
        y = np.clip(y[mask], 0.0, 1.0)
        n, d = x.shape
        if n == 0:
            raise ValueError("No valid training rows after filtering non-finite values")

        self.mean_ = np.mean(x, axis=0)
        std = np.std(x, axis=0, ddof=0)
        self.std_ = np.where(std > 1e-12, std, 1.0)

        unique_y = np.unique(y)
        if len(unique_y) < 2:
            self.weights_ = np.zeros(d, dtype=float)
            self.intercept_ = 0.0
            self.constant_prob_ = float(unique_y[0])
            return self

        self.constant_prob_ = None
        xs = (x - self.mean_) / self.std_

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:-1]
            b = float(params[-1])
            logits = xs @ w + b
            # Numerically stable binary cross-entropy: log(1 + exp(logits)) - y * logits
            nll = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
            reg = 0.5 * self.l2 * float(w @ w) / n
            probs = special.expit(logits)
            diff = (probs - y) / n
            grad_w = xs.T @ diff + (self.l2 / n) * w
            grad_b = float(np.sum(diff))
            return nll + reg, np.append(grad_w, grad_b)

        init = np.zeros(d + 1, dtype=float)
        result = optimize.minimize(loss_and_grad, init, jac=True, method="L-BFGS-B")
        self.weights_ = np.asarray(result.x[:-1], dtype=float)
        self.intercept_ = float(result.x[-1])
        return self

    def predict_proba(self, features: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Predict calibrated probability that the primary trade is profitable."""
        if self.mean_ is None or self.std_ is None or self.weights_ is None:
            raise RuntimeError("MetaLabelFilter must be fitted before calling predict_proba")
        x = self._to_matrix(features)
        if self.constant_prob_ is not None:
            return np.full(x.shape[0], self.constant_prob_, dtype=float)
        xs = (x - self.mean_) / self.std_
        logits = xs @ self.weights_ + self.intercept_
        return np.asarray(special.expit(logits), dtype=float)

    @staticmethod
    def bet_size(probabilities: np.ndarray | float) -> np.ndarray:
        """Convert meta-probabilities to long-only sizing multipliers in [0, 1].

        Maps `p <= 0.5` to `0.0` (do not take the trade) and scales linearly to `1.0` at `p = 1.0`.
        """
        arr = np.atleast_1d(np.asarray(probabilities, dtype=float))
        return np.clip(2.0 * arr - 1.0, 0.0, 1.0)
