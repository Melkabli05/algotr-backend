"""Capital Allocation Marketplace where strategies submit risk- and cost-adjusted proposals.

Rather than selecting solely by highest historical Sharpe, allocates capital across competing
proposals using net expected Sharpe discounted by epistemic uncertainty and correlation with
the existing book, subject to liquidity caps, requested capital limits, and per-strategy caps.
Unallocated capital remains explicitly in `cash_reserve_usd`.
"""

from collections.abc import Sequence

from pydantic import BaseModel, Field


class CapitalProposal(BaseModel, frozen=True):
    """Structured capital bid submitted by one strategy or sleeve."""

    strategy: str = Field(min_length=1, max_length=64)
    expected_annual_return: float
    expected_annual_vol: float = Field(gt=0.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    cost_bps: float = Field(default=10.0, ge=0.0)
    annual_turnover: float = Field(default=2.0, ge=0.0)
    liquidity_cap_usd: float = Field(gt=0.0)
    requested_capital_usd: float = Field(ge=0.0)
    correlation_with_book: float = Field(default=0.0, ge=-1.0, le=1.0)


class MarketplaceAllocation(BaseModel, frozen=True):
    """Resulting capital awards, portfolio weights, utility scores, and explicit rejections."""

    total_capital_usd: float
    allocated_usd: dict[str, float]
    weights: dict[str, float]
    cash_reserve_usd: float
    scores: dict[str, float]
    rejected: dict[str, str]


def allocate_marketplace(
    proposals: Sequence[CapitalProposal],
    total_capital_usd: float,
    *,
    max_strategy_share: float = 0.40,
    max_uncertainty: float = 0.80,
    min_net_sharpe: float = 0.20,
) -> MarketplaceAllocation:
    """Allocate `total_capital_usd` across competing proposals, including zero awards."""
    if total_capital_usd < 0.0:
        raise ValueError("total_capital_usd must be >= 0")
    names = [prop.strategy for prop in proposals]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate strategy names in proposals")

    scores: dict[str, float] = {}
    rejected: dict[str, str] = {}
    eligible: list[tuple[CapitalProposal, float, float]] = []

    for prop in proposals:
        net_return = prop.expected_annual_return - (prop.annual_turnover * prop.cost_bps / 10_000.0)
        net_sharpe = net_return / prop.expected_annual_vol
        corr_penalty = 1.0 - 0.5 * max(0.0, prop.correlation_with_book)
        utility = net_sharpe * (1.0 - prop.uncertainty) * corr_penalty
        scores[prop.strategy] = float(max(utility, 0.0))

        if prop.uncertainty >= max_uncertainty:
            rejected[prop.strategy] = (
                f"Uncertainty {prop.uncertainty:.2f} >= ceiling {max_uncertainty:.2f}"
            )
            continue
        if net_sharpe < min_net_sharpe:
            rejected[prop.strategy] = f"Net Sharpe {net_sharpe:.2f} < hurdle {min_net_sharpe:.2f}"
            continue
        if prop.requested_capital_usd <= 0.0 or utility <= 0.0:
            rejected[prop.strategy] = "Zero requested capital or non-positive risk-adjusted utility"
            continue

        cap = min(
            prop.requested_capital_usd,
            prop.liquidity_cap_usd,
            max_strategy_share * total_capital_usd,
        )
        eligible.append((prop, float(utility), float(cap)))

    allocated: dict[str, float] = {prop.strategy: 0.0 for prop in proposals}
    if eligible and total_capital_usd > 0.0:
        remaining = float(total_capital_usd)
        pool = list(eligible)
        while pool and remaining > 1e-6:
            total_utility = sum(u for _, u, _ in pool)
            if total_utility <= 0.0:
                break
            saturated: list[int] = []
            for idx, (prop, u, cap) in enumerate(pool):
                room = cap - allocated[prop.strategy]
                if room <= 1e-6:
                    saturated.append(idx)
                    continue
                share = remaining * (u / total_utility)
                if share >= room:
                    allocated[prop.strategy] += room
                    remaining -= room
                    saturated.append(idx)
            if not saturated:
                for prop, u, _cap in pool:
                    allocated[prop.strategy] += remaining * (u / total_utility)
                remaining = 0.0
                break
            pool = [item for idx, item in enumerate(pool) if idx not in set(saturated)]

    allocated_sum = float(sum(allocated.values()))
    cash_reserve = float(max(0.0, total_capital_usd - allocated_sum))
    weights = {
        name: (float(val / total_capital_usd) if total_capital_usd > 0.0 else 0.0)
        for name, val in allocated.items()
    }
    return MarketplaceAllocation(
        total_capital_usd=float(total_capital_usd),
        allocated_usd=allocated,
        weights=weights,
        cash_reserve_usd=cash_reserve,
        scores=scores,
        rejected=rejected,
    )
