"""Multi-Portfolio Management profiles isolating risk, reserves, strategies, and Shariah policy."""

from datetime import datetime
from uuid import UUID, uuid4

import sqlalchemy as sa
from pydantic import BaseModel, Field
from sqlalchemy.engine import Connection

from app.core.tables import portfolios
from app.features.compliance.standards import StandardName


class PortfolioCreateRequest(BaseModel, frozen=True):
    """Configuration defining an isolated portfolio mandate."""

    name: str = Field(min_length=1, max_length=64)
    shariah_standard: StandardName = "AAOIFI_21"
    capital_usd: float = Field(gt=0.0)
    max_gross: float = Field(default=1.0, gt=0.0, le=1.0)
    max_drawdown: float = Field(default=0.15, gt=0.0, le=1.0)
    max_single_name: float = Field(default=0.15, gt=0.0, le=1.0)
    cash_reserve_ratio: float = Field(default=0.10, ge=0.0, lt=1.0)
    allowed_strategies: list[str] = Field(default_factory=list)
    active: bool = True


class PortfolioProfile(BaseModel, frozen=True):
    """Persisted multi-portfolio mandate record."""

    id: UUID
    created: datetime
    name: str
    shariah_standard: str
    capital_usd: float
    max_gross: float
    max_drawdown: float
    max_single_name: float
    cash_reserve_ratio: float
    allowed_strategies: list[str]
    active: bool


class PortfolioPolicyCheck(BaseModel, frozen=True):
    """Result of validating a proposed allocation against one portfolio's isolated mandate."""

    portfolio: str
    strategy: str
    allowed: bool
    effective_gross_cap: float
    projected_gross: float
    reasons: list[str]


def create_portfolio(connection: Connection, request: PortfolioCreateRequest) -> PortfolioProfile:
    """Create a new isolated portfolio profile in `platform.portfolios`."""
    row = (
        connection.execute(
            sa.insert(portfolios)
            .values(
                id=uuid4(),
                name=request.name,
                shariah_standard=request.shariah_standard,
                capital_usd=request.capital_usd,
                max_gross=request.max_gross,
                max_drawdown=request.max_drawdown,
                max_single_name=request.max_single_name,
                cash_reserve_ratio=request.cash_reserve_ratio,
                allowed_strategies=request.allowed_strategies,
                active=request.active,
            )
            .returning(*portfolios.c)
        )
        .mappings()
        .one()
    )
    return PortfolioProfile.model_validate(dict(row))


def list_portfolios(connection: Connection) -> list[PortfolioProfile]:
    """List all configured portfolio mandates ordered by name."""
    rows = connection.execute(sa.select(portfolios).order_by(portfolios.c.name)).mappings().all()
    return [PortfolioProfile.model_validate(dict(row)) for row in rows]


def get_portfolio(connection: Connection, name: str) -> PortfolioProfile | None:
    """Fetch a single portfolio mandate by unique `name`."""
    row = (
        connection.execute(sa.select(portfolios).where(portfolios.c.name == name))
        .mappings()
        .one_or_none()
    )
    return None if row is None else PortfolioProfile.model_validate(dict(row))


def check_portfolio_policy(
    connection: Connection,
    name: str,
    *,
    strategy: str,
    proposed_weight: float,
    current_gross: float,
) -> PortfolioPolicyCheck:
    """Validate whether a proposed position fits inside portfolio `name`'s isolated policy."""
    profile = get_portfolio(connection, name)
    if profile is None:
        return PortfolioPolicyCheck(
            portfolio=name,
            strategy=strategy,
            allowed=False,
            effective_gross_cap=0.0,
            projected_gross=current_gross + proposed_weight,
            reasons=[f"Portfolio '{name}' does not exist"],
        )

    effective_cap = min(profile.max_gross, 1.0 - profile.cash_reserve_ratio)
    projected = float(current_gross + proposed_weight)
    reasons: list[str] = []

    if not profile.active:
        reasons.append(f"Portfolio '{name}' is inactive")
    if profile.allowed_strategies and strategy not in profile.allowed_strategies:
        reasons.append(f"Strategy '{strategy}' is not permitted in portfolio '{name}'")
    if proposed_weight > profile.max_single_name + 1e-9:
        reasons.append(
            f"Proposed weight {proposed_weight:.2%} exceeds single-name cap "
            f"{profile.max_single_name:.2%}"
        )
    if projected > effective_cap + 1e-9:
        reasons.append(
            f"Projected gross {projected:.2%} exceeds effective cap {effective_cap:.2%} "
            f"(reserve {profile.cash_reserve_ratio:.0%})"
        )

    return PortfolioPolicyCheck(
        portfolio=name,
        strategy=strategy,
        allowed=(len(reasons) == 0),
        effective_gross_cap=effective_cap,
        projected_gross=projected,
        reasons=reasons,
    )
