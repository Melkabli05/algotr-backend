from datetime import UTC, date, datetime
from typing import Literal

import sqlalchemy as sa
from alpaca.trading.client import TradingClient
from pydantic import BaseModel
from sqlalchemy.engine import Connection

from app.core.compliance import Screening, ShariahScreen
from app.core.tables import compliance_verdicts
from app.features.compliance import standards, verdicts
from app.features.compliance.standards import FundamentalsSnapshot, ShariahVerdict, StandardName
from app.features.portfolio import service as portfolio

ImpactAction = Literal["none", "monitor", "freeze_buys", "liquidate"]


class HeldScreening(BaseModel):
    symbol: str
    market_value: float
    screening: Screening


class EvaluateRequest(BaseModel, frozen=True):
    """Request to evaluate a point-in-time issuer snapshot against a Shariah rulebook."""

    snapshot: FundamentalsSnapshot
    standard: StandardName = "AAOIFI_21"
    source: str = "manual"
    persist: bool = True


class VerdictRecord(BaseModel, frozen=True):
    """Persisted bi-temporal compliance verdict row from `platform.compliance_verdicts`."""

    id: int
    symbol: str
    standard: str
    as_of: date
    recorded_at: datetime
    status: str
    allowed: bool
    business_passed: bool
    debt_ratio: float | None
    cash_ratio: float | None
    receivables_ratio: float | None
    impure_income_ratio: float | None
    min_headroom: float | None
    source: str
    rationale: str


class HeldImpact(BaseModel, frozen=True):
    """Compliance impact assessment for one currently held portfolio position."""

    symbol: str
    market_value: float
    standard: str
    status: str
    allowed: bool
    as_of: date | None
    action_required: ImpactAction
    rationale: str


def holdings(trading: TradingClient, screen: ShariahScreen) -> list[HeldScreening]:
    """Every position with today's verdict: a name that dropped off the lists shows here."""
    return [
        HeldScreening(
            symbol=position.symbol,
            market_value=position.market_value,
            screening=screen.screen(symbol_of(position.symbol, position.asset_class)),
        )
        for position in portfolio.list_positions(trading)
    ]


def symbol_of(held: str, asset_class: str | None) -> str:
    """Alpaca reports a coin position as BTCUSD; the screen reads BTC/USD."""
    if asset_class == "crypto" and "/" not in held and held.endswith("USD"):
        return f"{held.removesuffix('USD')}/USD"
    return held


def evaluate_and_record(connection: Connection, req: EvaluateRequest) -> ShariahVerdict:
    """Evaluate `req.snapshot` under `req.standard` and optionally append to Postgres."""
    verdict = standards.evaluate(req.snapshot, req.standard)
    if req.persist:
        verdicts.record_verdict(connection, verdict, source=req.source)
    return verdict


def verdict_history(
    connection: Connection,
    symbol: str,
    *,
    standard: StandardName | None = None,
    as_of: date | None = None,
    limit: int = 20,
) -> list[VerdictRecord]:
    """Read immutable compliance verdict history for `symbol`, optionally point-in-time."""
    stmt = (
        sa.select(compliance_verdicts)
        .where(compliance_verdicts.c.symbol == symbol.upper())
        .order_by(
            compliance_verdicts.c.as_of.desc(),
            compliance_verdicts.c.recorded_at.desc(),
            compliance_verdicts.c.id.desc(),
        )
        .limit(limit)
    )
    if standard is not None:
        stmt = stmt.where(compliance_verdicts.c.standard == standard)
    if as_of is not None:
        stmt = stmt.where(compliance_verdicts.c.as_of <= as_of)
    rows = connection.execute(stmt).mappings().all()
    return [VerdictRecord.model_validate(dict(row)) for row in rows]


def _action_for_status(status: str) -> ImpactAction:
    if status == "compliant":
        return "none"
    if status == "watch":
        return "monitor"
    if status == "liquidation_window":
        return "liquidate"
    return "freeze_buys"


def portfolio_impact(
    connection: Connection,
    trading: TradingClient,
    *,
    standard: StandardName = "AAOIFI_21",
    as_of: date | None = None,
) -> list[HeldImpact]:
    """Inspect every held position against its point-in-time bi-temporal Shariah verdict."""
    target_date = as_of or date.today()
    impacts: list[HeldImpact] = []
    for position in portfolio.list_positions(trading):
        ticker = symbol_of(position.symbol, position.asset_class).upper()
        found = verdicts.verdict_as_of(connection, ticker, standard, target_date)
        if found is None:
            impacts.append(
                HeldImpact(
                    symbol=ticker,
                    market_value=position.market_value,
                    standard=standard,
                    status="unscreened",
                    allowed=False,
                    as_of=None,
                    action_required="freeze_buys",
                    rationale=f"No {standard} verdict on record as of {target_date.isoformat()}",
                )
            )
            continue
        m = found._mapping
        status = str(m["status"])
        impacts.append(
            HeldImpact(
                symbol=ticker,
                market_value=position.market_value,
                standard=standard,
                status=status,
                allowed=bool(m["allowed"]),
                as_of=m["as_of"],
                action_required=_action_for_status(status),
                rationale=str(m["rationale"]),
            )
        )
    return impacts


class ShariahAuditReport(BaseModel, frozen=True):
    """Point-in-time summary of compliance status across all screened issuers."""

    generated_at: datetime
    standard: StandardName
    total_verdicts: int
    compliant_count: int
    watch_count: int
    breached_count: int
    non_compliant_symbols: list[str]
    recent_verdicts: list[VerdictRecord]


def audit_report(
    connection: Connection,
    *,
    standard: StandardName = "AAOIFI_21",
    limit: int = 100,
) -> ShariahAuditReport:
    """Build an auditable summary report of latest compliance verdict per symbol."""
    rows = (
        connection.execute(
            sa.select(compliance_verdicts)
            .where(compliance_verdicts.c.standard == standard)
            .order_by(
                compliance_verdicts.c.as_of.desc(),
                compliance_verdicts.c.recorded_at.desc(),
                compliance_verdicts.c.id.desc(),
            )
            .limit(max(limit * 4, 200))
        )
        .mappings()
        .all()
    )
    records = [VerdictRecord.model_validate(dict(row)) for row in rows]
    latest_by_symbol: dict[str, VerdictRecord] = {}
    for rec in records:
        if rec.symbol not in latest_by_symbol:
            latest_by_symbol[rec.symbol] = rec

    compliant = sum(1 for r in latest_by_symbol.values() if r.status == "compliant")
    watch = sum(1 for r in latest_by_symbol.values() if r.status == "watch")
    breached = sorted(sym for sym, r in latest_by_symbol.items() if not r.allowed)

    return ShariahAuditReport(
        generated_at=datetime.now(UTC),
        standard=standard,
        total_verdicts=len(latest_by_symbol),
        compliant_count=compliant,
        watch_count=watch,
        breached_count=len(breached),
        non_compliant_symbols=breached,
        recent_verdicts=records[:limit],
    )
