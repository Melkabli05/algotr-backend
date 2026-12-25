import math
from collections.abc import Sequence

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
