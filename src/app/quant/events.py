"""Event Intelligence Engine implementing MacKinlay (1997) market-model event studies.

Measures whether discrete corporate, macro, or regulatory events produce statistically
significant cumulative abnormal returns (CAR) or volatility shifts relative to a strictly
pre-event estimation window, preventing unverified narrative assumptions.
"""

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy import stats


class EventStudyResult(BaseModel, frozen=True):
    """Aggregate abnormal-return and volatility-shift diagnostics across events."""

    event_count: int
    pre_window: int
    post_window: int
    mean_car: float
    std_car: float
    t_stat: float
    p_value: float
    hit_rate: float
    vol_ratio_post_vs_pre: float
    predictive: bool


def event_study(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
    event_dates: Sequence[date],
    *,
    estimation_window: int = 60,
    pre_window: int = 1,
    post_window: int = 5,
) -> EventStudyResult:
    """Estimate cumulative abnormal returns around `event_dates` using pre-event OLS."""
    if estimation_window < 10:
        raise ValueError("estimation_window must be >= 10")
    if pre_window < 0 or post_window < 1:
        raise ValueError("pre_window must be >= 0 and post_window must be >= 1")

    aligned = pd.concat(
        [asset_returns.astype(float).rename("a"), benchmark_returns.astype(float).rename("b")],
        axis=1,
        join="inner",
    ).dropna()
    if aligned.empty or not event_dates:
        return EventStudyResult(
            event_count=0,
            pre_window=pre_window,
            post_window=post_window,
            mean_car=0.0,
            std_car=0.0,
            t_stat=0.0,
            p_value=1.0,
            hit_rate=0.0,
            vol_ratio_post_vs_pre=1.0,
            predictive=False,
        )

    idx_dates = pd.DatetimeIndex(aligned.index).tz_localize(None).normalize()
    aligned_norm = aligned.copy()
    aligned_norm.index = idx_dates

    cars: list[float] = []
    vol_ratios: list[float] = []
    n = len(aligned_norm)

    for raw_date in event_dates:
        stamp = pd.Timestamp(raw_date).normalize()
        pos = int(idx_dates.searchsorted(stamp, side="left"))
        if pos >= n:
            continue
        est_end = pos - pre_window
        est_start = est_end - estimation_window
        evt_start = pos - pre_window
        evt_end = pos + post_window + 1
        if est_start < 0 or evt_end > n or est_end - est_start < 10:
            continue

        est = aligned_norm.iloc[est_start:est_end]
        evt = aligned_norm.iloc[evt_start:evt_end]
        b_est = est["b"].to_numpy(dtype=float)
        a_est = est["a"].to_numpy(dtype=float)
        b_var = float(np.var(b_est, ddof=1))
        if b_var > 1e-12:
            beta = float(np.cov(a_est, b_est, ddof=1)[0, 1] / b_var)
            alpha = float(np.mean(a_est) - beta * np.mean(b_est))
        else:
            beta = 0.0
            alpha = float(np.mean(a_est))

        expected = alpha + beta * evt["b"].to_numpy(dtype=float)
        abnormal = evt["a"].to_numpy(dtype=float) - expected
        cars.append(float(np.sum(abnormal)))

        pre_vol = float(np.std(a_est, ddof=1))
        post_vol = float(np.std(evt["a"].to_numpy(dtype=float), ddof=1)) if len(evt) >= 2 else 0.0
        if pre_vol > 1e-12:
            vol_ratios.append(post_vol / pre_vol)

    count = len(cars)
    if count == 0:
        return EventStudyResult(
            event_count=0,
            pre_window=pre_window,
            post_window=post_window,
            mean_car=0.0,
            std_car=0.0,
            t_stat=0.0,
            p_value=1.0,
            hit_rate=0.0,
            vol_ratio_post_vs_pre=1.0,
            predictive=False,
        )

    arr = np.array(cars, dtype=float)
    mean_car = float(np.mean(arr))
    std_car = float(np.std(arr, ddof=1)) if count >= 2 else 0.0
    if count >= 2 and std_car > 1e-12:
        t_stat = float(mean_car / (std_car / np.sqrt(count)))
        p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=count - 1)))
    else:
        t_stat = 0.0
        p_val = 1.0
    hit_rate = float(np.mean(arr > 0.0))
    mean_vol_ratio = float(np.mean(vol_ratios)) if vol_ratios else 1.0

    return EventStudyResult(
        event_count=count,
        pre_window=pre_window,
        post_window=post_window,
        mean_car=mean_car,
        std_car=std_car,
        t_stat=t_stat,
        p_value=p_val,
        hit_rate=hit_rate,
        vol_ratio_post_vs_pre=mean_vol_ratio,
        predictive=(count >= 5 and p_val < 0.05),
    )
