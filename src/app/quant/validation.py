import itertools
from collections.abc import Sequence

import numpy as np
import pandas as pd
from arch.bootstrap import StationaryBootstrap, optimal_block_length
from pydantic import BaseModel
from scipy import stats

EULER_GAMMA = 0.5772156649015329
CONFIDENCE = 0.95


def effective_sample_size(returns: pd.Series) -> float:
    """Conservative effective sample size using a Bartlett/Newey-West long-run variance."""
    values = returns.dropna().to_numpy(dtype=float)
    n = len(values)
    if n < 3:
        return float(n)
    centered = values - values.mean()
    variance = float(np.dot(centered, centered) / n)
    if variance <= 1e-18:
        return float(n)
    bandwidth = min(n - 1, max(1, int(4 * (n / 100) ** (2 / 9))))
    long_run_ratio = 1.0
    for lag in range(1, bandwidth + 1):
        rho = float(np.dot(centered[lag:], centered[:-lag]) / ((n - lag) * variance))
        weight = 1.0 - lag / (bandwidth + 1.0)
        long_run_ratio += 2.0 * weight * rho
    # Never allow negative serial dependence to manufacture more observations than exist.
    return float(np.clip(n / max(long_run_ratio, 1.0), 2.0, n))


def probabilistic_sharpe(returns: pd.Series, benchmark: float = 0.0) -> float:
    """Chance the true per-period Sharpe ratio beats `benchmark`, allowing for skew and fat tails.

    Bailey and López de Prado, "The Sharpe ratio efficient frontier" (2012).
    """
    if returns.std(ddof=1) == 0:
        return 0.0
    sharpe = float(returns.mean() / returns.std(ddof=1))
    skew = float(stats.skew(returns))
    kurtosis = float(stats.kurtosis(returns, fisher=False))
    spread = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
    if not np.isfinite(spread) or spread <= 0.0:
        return 0.0
    n_eff = max(2.0, effective_sample_size(returns))
    return float(stats.norm.cdf((sharpe - benchmark) * np.sqrt(n_eff - 1.0) / np.sqrt(spread)))


def expected_max_sharpe(trials: int, observations: int, spread: float | None = None) -> float:
    """The best per-period Sharpe ratio that `trials` strategies with no skill would show by luck.

    The trials' Sharpe ratios scatter by `spread`, the measured standard deviation of their
    per-period Sharpe ratios, but never by less than one standard error of a Sharpe estimate:
    a narrow measured spread from near-identical variants must not lower the bar.
    """
    if trials < 2:
        return 0.0
    spread = max(1 / np.sqrt(observations), spread or 0.0)
    return float(
        spread
        * (
            (1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / trials)
            + EULER_GAMMA * stats.norm.ppf(1 - 1 / (trials * np.e))
        )
    )


def deflated_sharpe(returns: pd.Series, trials: int, spread: float | None = None) -> float:
    """Chance of real skill after discounting the luck of picking the best of `trials` strategies.

    Bailey and López de Prado, "The Deflated Sharpe Ratio" (2014).
    """
    observations = max(2, int(effective_sample_size(returns)))
    return probabilistic_sharpe(returns, expected_max_sharpe(trials, observations, spread))


HURDLE_T = 3.0
PBO_PARTITIONS = 8


def sharpe_t_statistic(returns: pd.Series) -> float:
    """The Sharpe ratio expressed as a t-statistic: per-period Sharpe times the square root of T.

    Harvey, Liu and Zhu (2016) argue a new finding needs a t-statistic above 3, not 2.
    """
    if returns.std(ddof=1) == 0:
        return 0.0
    n_eff = effective_sample_size(returns)
    return float(returns.mean() / returns.std(ddof=1) * np.sqrt(n_eff))


def probability_of_overfitting(
    returns: pd.DataFrame, partitions: int = PBO_PARTITIONS, embargo: int = 0
) -> float:
    """How often the best candidate in one half of the history ranks below the median in the other.

    Combinatorially symmetric cross-validation (Bailey, Borwein, López de Prado and Zhu, 2017):
    every way of choosing half of `partitions` equal time slices as the training set is tried.
    When `embargo > 0`, observations immediately adjacent to test blocks are excluded from train
    to reduce serial-correlation leakage. A value near 0 means the winner stays a winner; near
    0.5 or more means picking it was luck.
    """
    if returns.shape[1] < 2:
        raise ValueError("Overfitting needs at least two candidates to compare")
    slices = np.array_split(np.arange(len(returns)), partitions)
    values = returns.to_numpy()
    logits = []
    for train_ids in itertools.combinations(range(partitions), partitions // 2):
        test_ids = {i for i in range(partitions) if i not in train_ids}
        test = np.concatenate([slices[i] for i in sorted(test_ids)])
        if embargo > 0:
            train_parts = []
            for i in train_ids:
                block = slices[i]
                if (i - 1) in test_ids:
                    block = block[embargo:]
                if (i + 1) in test_ids and embargo < len(block):
                    block = block[:-embargo]
                elif (i + 1) in test_ids:
                    block = block[:0]
                if len(block):
                    train_parts.append(block)
            if not train_parts:
                continue
            train = np.concatenate(train_parts)
        else:
            train = np.concatenate([slices[i] for i in train_ids])
        best = int(np.argmax(sharpe_of(values[train])))
        rank = stats.rankdata(sharpe_of(values[test]))[best] / (values.shape[1] + 1)
        logits.append(np.log(rank / (1 - rank)))
    return float(np.mean(np.array(logits) <= 0))


def sharpe_of(values: np.ndarray) -> np.ndarray:
    spread = values.std(axis=0, ddof=1)
    return np.divide(values.mean(axis=0), spread, out=np.zeros(values.shape[1]), where=spread > 0)


def consistency(returns: pd.Series, partitions: int = PBO_PARTITIONS) -> float:
    """Share of equal time slices in which the strategy made money.

    A high Sharpe earned in one lucky stretch scores low here; a steady edge scores high.
    """
    slices = np.array_split(returns.to_numpy(), partitions)
    return float(np.mean([piece.mean() > 0 for piece in slices]))


def reliability(sharpes: Sequence[float], floor: float = 0.0) -> dict[str, float]:
    """How stable a result is across independent runs of the same recipe (seeds).

    The spread matters as much as the median: a recipe that is good on average but wildly
    different from seed to seed cannot be trusted with one training run.
    """
    values = np.asarray(sharpes, dtype=float)
    low, high = np.percentile(values, [25, 75])
    return {
        "median": float(np.median(values)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "spread": float(high - low),
        "share_above": float(np.mean(values > floor)),
    }


SHARPE_TEST_LEVEL = 0.10
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 20260101


def sharpe_gap(values: np.ndarray) -> float:
    spread = values.std(axis=0, ddof=1)
    if np.any(spread == 0):
        return 0.0
    return float(values[:, 0].mean() / spread[0] - values[:, 1].mean() / spread[1])


def _studentized_se(paired: np.ndarray) -> float:
    """Asymptotic SE of the difference of two Sharpe ratios (Jobson-Korkie / Memmel)."""
    n = len(paired)
    if n < 3:
        return 1.0
    r1, r2 = paired[:, 0], paired[:, 1]
    s1, s2 = float(np.std(r1, ddof=1)), float(np.std(r2, ddof=1))
    if s1 <= 0.0 or s2 <= 0.0:
        return 1.0
    sr1, sr2 = float(np.mean(r1)) / s1, float(np.mean(r2)) / s2
    rho = float(np.corrcoef(r1, r2)[0, 1])
    if not np.isfinite(rho):
        rho = 0.0
    theta = (1.0 / n) * (2.0 * (1.0 - rho) + 0.5 * (sr1**2 + sr2**2 - 2.0 * sr1 * sr2 * rho**2))
    return float(np.sqrt(max(theta, 1e-12)))


def sharpe_difference_p(
    strategy: pd.Series, benchmark: pd.Series, reps: int = BOOTSTRAP_REPS
) -> float:
    """Chance of a Sharpe lead this large if the strategy were no better than the benchmark.

    One-sided studentized stationary bootstrap (Ledoit and Wolf, 2008) with Politis-White optimal
    block length and Phipson-Smyth (2010) finite-sample continuity correction.
    """
    paired = pd.concat([strategy, benchmark], axis=1, join="inner").dropna().to_numpy()
    observed = sharpe_gap(paired)
    if len(paired) < 3 * 2:
        return 1.0
    gaps = paired[:, 0] - paired[:, 1]
    if np.all(gaps == gaps[0]):
        return 0.0 if observed > 0 else 1.0
    obs_se = _studentized_se(paired)
    t_obs = observed / obs_se

    def t_stat(values: np.ndarray) -> float:
        return (sharpe_gap(values) - observed) / _studentized_se(values)

    block = float(optimal_block_length(gaps)["stationary"].iloc[0])
    bootstrap = StationaryBootstrap(max(round(block), 1), paired, seed=BOOTSTRAP_SEED)
    draws = bootstrap.apply(t_stat, reps).ravel()
    exceedances = int(np.sum(draws >= t_obs))
    return float((exceedances + 1) / (reps + 1))


class PurgedFold(BaseModel, frozen=True):
    """One chronological expanding-window walk-forward fold with purge and embargo gaps."""

    fold: int
    train_indices: list[int]
    test_indices: list[int]
    purged_count: int
    embargoed_count: int


def purged_walk_forward_splits(
    n_samples: int,
    *,
    n_splits: int = 5,
    test_size: int | None = None,
    purge: int = 0,
    embargo: int = 0,
) -> list[PurgedFold]:
    """Build strictly chronological expanding walk-forward folds with purge/embargo gaps.

    For each fold, training indices end at least `purge` observations before the test block
    starts (`max(train) <= min(test) - 1 - purge`). `embargo` skips observations immediately
    after each test block when advancing to the next fold's test window.
    """
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if purge < 0 or embargo < 0:
        raise ValueError("purge and embargo must be >= 0")
    if n_samples <= 1:
        return []

    block = test_size if test_size is not None else max(1, n_samples // (n_splits + 1))
    if block < 1:
        raise ValueError("test_size must be >= 1")

    folds: list[PurgedFold] = []
    # Reserve at least one training bar + purge before the first test block.
    total_test_span = n_splits * block + max(0, n_splits - 1) * embargo
    first_test_start = n_samples - total_test_span
    if first_test_start - purge < 1:
        first_test_start = purge + 1

    for idx in range(n_splits):
        test_start = first_test_start + idx * (block + embargo)
        test_end = test_start + block
        if test_end > n_samples:
            break
        train_end = test_start - purge
        if train_end < 1:
            continue
        purged_n = min(purge, test_start)
        embargoed_n = min(embargo, max(0, n_samples - test_end)) if idx < n_splits - 1 else 0
        folds.append(
            PurgedFold(
                fold=len(folds),
                train_indices=list(range(0, train_end)),
                test_indices=list(range(test_start, test_end)),
                purged_count=purged_n,
                embargoed_count=embargoed_n,
            )
        )
    return folds
