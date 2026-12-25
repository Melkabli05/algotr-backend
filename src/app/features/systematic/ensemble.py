import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd

FLOOR = 0.1
TEMPERATURE = 0.1
FIRST_SPREAD = 0.03
MIN_ROUNDS = 3


def reward(value: float, spread: float) -> float:
    """A round's return as a reward in (0, 1), the range UCB1 needs; `spread` is a typical round."""
    return 0.5 * (1 + math.tanh(value / spread))


def scores(means: Sequence[float], counts: Sequence[int]) -> list[float]:
    """UCB1 (Auer, Cesa-Bianchi and Fischer, 2002): the mean reward plus sqrt(2 ln n / n_j)."""
    total = sum(counts)
    return [
        mean + math.sqrt(2 * math.log(total) / count)
        for mean, count in zip(means, counts, strict=True)
    ]


def discounted_mean(values: Sequence[float], decay: float = 0.85) -> float:
    """Exponentially weighted mean giving recent rounds more influence (non-stationary)."""
    arr = np.asarray(values, dtype=float)
    powers = np.arange(len(arr) - 1, -1, -1, dtype=float)
    weights = decay**powers
    return float(np.dot(weights, arr) / weights.sum())


def allocate(
    rewards: Sequence[Sequence[float]],
    floor: float = FLOOR,
    temperature: float = TEMPERATURE,
    decay: float = 0.85,
) -> list[float]:
    """Each arm's weight from its rewards: softmax over a floor.

    When every arm has the same number of observations (full-information monthly feedback),
    UCB1's exploration term is identical across arms and cancels under shift-invariant softmax;
    use exponentially weighted means instead to adapt to regime changes. When pull counts differ,
    fall back to UCB1 scores. Until every arm has a round they share equally.
    """
    arms = len(rewards)
    if not all(rewards):
        return [1 / arms] * arms
    counts = [len(each) for each in rewards]
    if len(set(counts)) == 1:
        ranked = [discounted_mean(each, decay) for each in rewards]
    else:
        ranked = scores([float(np.mean(each)) for each in rewards], counts)
    shifted = np.exp((np.array(ranked) - max(ranked)) / temperature)
    mix: list[float] = (floor + (1 - arms * floor) * shifted / shifted.sum()).tolist()
    return mix


class Replay:
    """The ensemble's daily returns and monthly weights, and the weights it would use next."""

    def __init__(self, returns: pd.Series, weights: pd.DataFrame, latest: dict[str, float]) -> None:
        self.returns = returns
        self.weights = weights
        self.latest = latest


def replay(
    agents: pd.DataFrame,
    floor: float = FLOOR,
    temperature: float = TEMPERATURE,
    *,
    risk_adjusted: bool = False,
) -> Replay:
    """Run adaptive expert weighting over agents' daily returns, a round a month, strictly causal.

    The weights of a month come from the rewards of the months before it; at its end each agent's
    return (or volatility-normalized return when `risk_adjusted=True`) becomes one more reward.
    """
    rewards: dict[str, list[float]] = {name: [] for name in agents}
    monthly: list[float] = []
    chosen: dict[pd.Period, list[float]] = {}
    parts: list[pd.Series] = []
    for month, block in agents.groupby(agents.index.to_period("M")):
        mix = allocate([rewards[name] for name in agents], floor, temperature)
        chosen[month] = mix
        parts.append(block @ np.array(mix))
        earned = (1 + block).prod() - 1
        if risk_adjusted:
            vols = block.std(ddof=1).clip(lower=1e-4) * np.sqrt(max(len(block), 1))
            scores_month = earned / vols
        else:
            scores_month = earned
        monthly += scores_month.tolist()
        spread = float(np.std(monthly)) if len(monthly) >= MIN_ROUNDS else FIRST_SPREAD
        for name in agents:
            rewards[name].append(reward(float(scores_month[name]), max(spread, 1e-4)))
    latest = allocate([rewards[name] for name in agents], floor, temperature)
    return Replay(
        pd.concat(parts) if parts else pd.Series(dtype=float),
        pd.DataFrame(chosen, index=list(agents)).T,
        dict(zip(agents, latest, strict=True)),
    )


def bayesian_model_averaging(
    strategy_returns: pd.DataFrame,
    *,
    prior_precision: float = 1.0,
    floor: float = 0.0,
    temperature: float = 1.0,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Posterior-shrunk Sharpe softmax allocation across strategy return columns."""
    cols = [str(c) for c in strategy_returns.columns]
    k = len(cols)
    if k == 0:
        return {}
    if k == 1:
        return {cols[0]: 1.0}

    shrunk: list[float] = []
    for name in cols:
        series = strategy_returns[name].dropna().astype(float)
        n = len(series)
        std = float(series.std(ddof=1)) if n >= 2 else 0.0
        if n < 2 or std <= 1e-12:
            shrunk.append(0.0)
            continue
        ann_sharpe = float(series.mean() / std * math.sqrt(periods_per_year))
        weight_data = n / (n + max(float(prior_precision), 0.0) * float(periods_per_year))
        shrunk.append(weight_data * ann_sharpe if math.isfinite(ann_sharpe) else 0.0)

    arr = np.asarray(shrunk, dtype=float)
    temp = max(float(temperature), 1e-6)
    shifted = np.exp((arr - float(np.max(arr))) / temp)
    probs = shifted / float(shifted.sum())
    eff_floor = min(max(float(floor), 0.0), 1.0 / k)
    blended = eff_floor + (1.0 - k * eff_floor) * probs
    return {name: float(w) for name, w in zip(cols, blended, strict=True)}


def thompson_allocate(
    rewards: Sequence[Sequence[float]],
    *,
    floor: float = FLOOR,
    seed: int = 42,
    samples: int = 512,
) -> list[float]:
    """Beta-Bernoulli Thompson Sampling allocation across arms with rewards in `[0, 1]`."""
    k = len(rewards)
    if k == 0:
        return []
    if not all(rewards):
        return [1.0 / k] * k

    alphas = np.array(
        [1.0 + float(np.sum(np.clip(np.asarray(arm, dtype=float), 0.0, 1.0))) for arm in rewards],
        dtype=float,
    )
    betas = np.array(
        [
            1.0 + float(np.sum(1.0 - np.clip(np.asarray(arm, dtype=float), 0.0, 1.0)))
            for arm in rewards
        ],
        dtype=float,
    )
    rng = np.random.default_rng(seed)
    draws = rng.beta(alphas, betas, size=(max(int(samples), 1), k))
    winners = np.argmax(draws, axis=1)
    win_probs = np.array([float(np.mean(winners == idx)) for idx in range(k)], dtype=float)
    eff_floor = min(max(float(floor), 0.0), 1.0 / k)
    mix = eff_floor + (1.0 - k * eff_floor) * win_probs
    return [float(x) for x in mix]


def regime_aware_select(
    strategy_returns: pd.DataFrame,
    regimes: pd.Series,
    current_regime: str,
    *,
    method: Literal["bma", "thompson"] = "bma",
    floor: float = 0.0,
    min_regime_obs: int = 20,
    seed: int = 42,
) -> tuple[dict[str, float], int]:
    """Select strategy weights conditioned on `current_regime` via BMA or Thompson Sampling."""
    cols = [str(c) for c in strategy_returns.columns]
    if not cols:
        return {}, 0
    aligned = strategy_returns.copy()
    aligned["_regime"] = regimes.reindex(aligned.index).astype(str)
    matched = aligned[aligned["_regime"] == str(current_regime)].drop(columns=["_regime"])
    subset = matched if len(matched) >= min_regime_obs else aligned.drop(columns=["_regime"])
    obs = len(subset)
    if method == "bma":
        return bayesian_model_averaging(subset, floor=floor), obs

    arm_rewards: list[list[float]] = []
    if isinstance(subset.index, pd.DatetimeIndex) and len(subset) >= 2:
        monthly_list = [
            (1.0 + block[cols]).prod() - 1.0
            for _, block in subset.groupby(subset.index.to_period("M"))
        ]
        period_df = pd.DataFrame(monthly_list) if len(monthly_list) >= 2 else subset[cols]
    else:
        period_df = subset[cols]

    flat = period_df.to_numpy(dtype=float).ravel()
    finite_flat = flat[np.isfinite(flat)]
    spread = max(
        float(np.std(finite_flat)) if finite_flat.size >= MIN_ROUNDS else FIRST_SPREAD, 1e-4
    )
    for name in cols:
        vals = period_df[name].dropna().astype(float).tolist()
        arm_rewards.append([reward(float(v), spread) for v in vals])
    weights_list = thompson_allocate(arm_rewards, floor=floor, seed=seed)
    return {name: float(w) for name, w in zip(cols, weights_list, strict=True)}, obs
