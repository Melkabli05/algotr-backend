"""Model Uncertainty Intelligence: ensemble disagreement and Mahalanobis OOD detection."""

from collections.abc import Sequence
from typing import Self

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy import stats


class UncertaintyAssessment(BaseModel, frozen=True):
    """Combined epistemic disagreement and out-of-distribution uncertainty score."""

    ensemble_mean: float
    ensemble_std: float
    disagreement_score: float
    ood_distance: float
    ood_score: float
    combined_uncertainty: float
    reliable: bool


class OodDetector:
    """Regularized Mahalanobis distance out-of-distribution detector for feature vectors."""

    def __init__(self, *, ridge: float = 1e-4) -> None:
        if ridge <= 0.0:
            raise ValueError("ridge must be > 0")
        self.ridge = float(ridge)
        self.mean_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self.dim_: int = 0

    def fit(self, features: pd.DataFrame | np.ndarray) -> Self:
        x = (
            features.to_numpy(dtype=float)
            if isinstance(features, pd.DataFrame)
            else np.asarray(features, dtype=float)
        )
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        mask = np.all(np.isfinite(x), axis=1)
        x = x[mask]
        if x.shape[0] < 2:
            raise ValueError("Need at least 2 finite rows to fit OodDetector")
        self.dim_ = int(x.shape[1])
        self.mean_ = np.mean(x, axis=0)
        cov = np.atleast_2d(np.asarray(np.cov(x, rowvar=False, ddof=1), dtype=float))
        reg_cov = cov + self.ridge * np.eye(self.dim_, dtype=float)
        self.inv_cov_ = np.linalg.inv(reg_cov)
        return self

    def distance(self, point: Sequence[float] | np.ndarray) -> float:
        """Compute Mahalanobis distance of `point` from the fitted training distribution."""
        if self.mean_ is None or self.inv_cov_ is None:
            raise RuntimeError("OodDetector must be fitted before calling distance")
        v = np.asarray(point, dtype=float).ravel()
        if v.shape[0] != self.dim_:
            raise ValueError(f"Expected feature vector of length {self.dim_}, got {v.shape[0]}")
        diff = v - self.mean_
        quad = max(float(diff @ self.inv_cov_ @ diff), 0.0)
        return float(np.sqrt(quad))


def assess_uncertainty(
    predictions: Sequence[float],
    *,
    ood_distance: float = 0.0,
    feature_dim: int = 1,
    scale: float = 0.02,
    max_uncertainty: float = 0.75,
) -> UncertaintyAssessment:
    """Combine ensemble prediction spread and Mahalanobis OOD distance into `[0, 1]`."""
    if not predictions:
        return UncertaintyAssessment(
            ensemble_mean=0.0,
            ensemble_std=0.0,
            disagreement_score=1.0,
            ood_distance=max(float(ood_distance), 0.0),
            ood_score=1.0,
            combined_uncertainty=1.0,
            reliable=False,
        )
    arr = np.asarray(predictions, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    denom = max(float(scale), 1e-12)
    disagreement = float(np.clip(1.0 - np.exp(-std / denom), 0.0, 1.0))

    d = max(float(ood_distance), 0.0)
    df = max(int(feature_dim), 1)
    ood_score = float(np.clip(stats.chi2.cdf(d**2, df=df), 0.0, 1.0)) if d > 0.0 else 0.0
    combined = float(np.clip(max(disagreement, 0.5 * disagreement + 0.5 * ood_score), 0.0, 1.0))

    return UncertaintyAssessment(
        ensemble_mean=mean,
        ensemble_std=std,
        disagreement_score=disagreement,
        ood_distance=d,
        ood_score=ood_score,
        combined_uncertainty=combined,
        reliable=(combined < max_uncertainty),
    )
