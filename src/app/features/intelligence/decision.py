"""Unified TradeDecision contract and fail-closed authorization evaluator.

Brings together market regime detection, supporting signals, forward outcome distribution,
marginal portfolio impact, independent risk checks, and point-in-time Shariah compliance
into a single auditable decision record stored in `platform.decisions`.
"""

from collections.abc import Callable, Mapping
from datetime import UTC, date, datetime, time
from typing import Literal
from uuid import UUID, uuid4

import pandas as pd
import sqlalchemy as sa
from pydantic import BaseModel, Field
from sqlalchemy.engine import Connection

from app.core import data_quality
from app.core.data_quality import DataReliabilityReport
from app.core.tables import breakers, compliance, decisions, trading_state
from app.features.compliance import verdicts
from app.features.compliance.standards import StandardName
from app.features.systematic.signals import Signal
from app.quant import regime_engine, scenarios
from app.quant.regime_engine import RegimeSnapshot
from app.quant.scenarios import OutcomeDistribution, PortfolioImpact

DecisionAction = Literal["authorize", "do_nothing", "reject"]


class ShariahAssessment(BaseModel, frozen=True):
    """Point-in-time Shariah compliance assessment attached to a decision."""

    symbol: str
    standard: str
    allowed: bool
    status: str
    as_of: date | None
    source: str
    rationale: str


class RiskAssessment(BaseModel, frozen=True):
    """Independent pre-trade risk and governance assessment."""

    approved: bool
    halted: bool
    active_breakers: list[str]
    gross_after: float
    max_gross: float
    breaches: list[str]
    reasons: list[str]


class DecisionRequest(BaseModel, frozen=True):
    """Input payload requesting a unified, auditable trade decision."""

    instrument: str = Field(min_length=1, max_length=32)
    strategy: str = Field(min_length=1, max_length=64)
    proposed_weight: float = Field(ge=0.0, le=1.0)
    current_weights: dict[str, float] = Field(default_factory=dict)
    supporting_signals: list[Signal] = Field(default_factory=list)
    cost_bps: float = Field(default=10.0, ge=0.0, le=1000.0)
    standard: StandardName = "AAOIFI_21"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty_override: float | None = Field(default=None, ge=0.0, le=1.0)
    max_uncertainty: float = Field(default=0.85, gt=0.0, le=1.0)
    max_single_name: float = Field(default=0.15, gt=0.0, le=1.0)
    max_sector: float = Field(default=0.40, gt=0.0, le=1.0)
    horizon_days: int = Field(default=21, ge=1, le=252)
    loss_limit: float | None = Field(default=0.10, gt=0.0, le=1.0)
    min_data_reliability: float = Field(default=70.0, ge=0.0, le=100.0)
    as_of: date | None = None
    persist: bool = True


class TradeDecision(BaseModel, frozen=True):
    """Structured, traceable output of the Algotr Intelligence Core."""

    id: UUID
    as_of: date
    instrument: str
    strategy: str
    market_regime: RegimeSnapshot
    supporting_signals: list[Signal]
    expected_distribution: OutcomeDistribution
    confidence: float
    uncertainty: float
    portfolio_impact: PortfolioImpact
    proposed_weight: float
    transaction_cost_bps: float
    transaction_cost_drag: float
    risk_assessment: RiskAssessment
    shariah_assessment: ShariahAssessment
    action: DecisionAction
    authorized: bool
    explanation: str
    evidence_refs: list[str]
    data_reliability: DataReliabilityReport | None = None


def shariah_status(
    connection: Connection,
    symbol: str,
    standard: StandardName,
    as_of: date,
) -> ShariahAssessment:
    """Resolve Shariah compliance strictly point-in-time and fail-closed when unscreened."""
    ticker = symbol.upper()
    verdict = verdicts.verdict_as_of(connection, ticker, standard, as_of)
    if verdict is not None:
        mapping = verdict._mapping
        return ShariahAssessment(
            symbol=ticker,
            standard=standard,
            allowed=bool(mapping["allowed"]),
            status=str(mapping["status"]),
            as_of=mapping["as_of"],
            source=f"compliance_verdicts:{mapping['source']}",
            rationale=str(mapping["rationale"]),
        )

    fallback = connection.execute(
        sa.select(
            compliance.c.allowed,
            compliance.c.reason,
            compliance.c.as_of,
        ).where(compliance.c.symbol == ticker)
    ).one_or_none()
    if fallback is not None:
        raw_as_of = fallback.as_of
        verdict_date = raw_as_of.date() if isinstance(raw_as_of, datetime) else raw_as_of
        allowed = bool(fallback.allowed)
        return ShariahAssessment(
            symbol=ticker,
            standard=standard,
            allowed=allowed,
            status="compliant" if allowed else "breached_freeze_buys",
            as_of=verdict_date,
            source="compliance",
            rationale=str(fallback.reason),
        )

    return ShariahAssessment(
        symbol=ticker,
        standard=standard,
        allowed=False,
        status="unscreened",
        as_of=None,
        source="missing",
        rationale=f"No Shariah compliance verdict on record for {ticker} (fail-closed)",
    )


def evaluate_decision(
    connection: Connection,
    request: DecisionRequest,
    closes: pd.DataFrame,
    *,
    etf_holdings: Mapping[str, Mapping[str, float]] | None = None,
    sector_of: Callable[[str], str] | None = None,
    seed: int = 42,
) -> TradeDecision:
    """Evaluate a proposed trade decision with fail-closed Shariah, risk, and uncertainty gates."""
    instrument = request.instrument.upper()
    upper_closes = closes.copy()
    upper_closes.columns = pd.Index([str(c).upper() for c in upper_closes.columns])
    if instrument not in upper_closes.columns:
        raise ValueError(f"No close series available for {instrument}")

    decision_date = request.as_of or date.today()
    inst_closes = upper_closes[instrument].dropna()
    if not inst_closes.empty:
        last_ts = pd.Timestamp(inst_closes.index[-1])
        eval_now = datetime.combine(last_ts.date(), time(23, 59), tzinfo=UTC)
    else:
        eval_now = datetime.combine(decision_date, time(23, 59), tzinfo=UTC)
    reliability = data_quality.reliability_score(
        upper_closes[instrument],
        instrument,
        eval_now,
        min_score=request.min_data_reliability,
    )
    regime = regime_engine.detect_regime(upper_closes[instrument])
    asset_returns = upper_closes.pct_change().dropna(how="all")

    normalized_current = {
        str(k).upper(): float(v) for k, v in request.current_weights.items() if float(v) != 0.0
    }
    impact = scenarios.marginal_portfolio_impact(
        normalized_current,
        instrument,
        request.proposed_weight,
        asset_returns,
        etf_holdings=etf_holdings,
        sector_of=sector_of,
        max_single_name=request.max_single_name,
        max_sector=request.max_sector,
    )

    inst_returns = (
        asset_returns[instrument].dropna()
        if instrument in asset_returns.columns
        else pd.Series(dtype=float)
    )
    distribution = scenarios.simulate_distribution(
        inst_returns,
        horizon_days=request.horizon_days,
        loss_limit=request.loss_limit,
        seed=seed,
    )

    shariah = shariah_status(connection, instrument, request.standard, decision_date)

    state_row = connection.execute(
        sa.select(trading_state.c.halted, trading_state.c.reason)
    ).one_or_none()
    halted = bool(state_row.halted) if state_row is not None else False
    halt_reason = str(state_row.reason) if state_row is not None and state_row.reason else None

    breaker_rows = connection.execute(
        sa.select(breakers.c.name).where(breakers.c.state != "closed").order_by(breakers.c.name)
    ).all()
    active_breaker_names = [str(row[0]) for row in breaker_rows]

    breaches: list[str] = []
    reasons: list[str] = []
    if halted:
        reasons.append(f"Trading halted: {halt_reason or 'manual/system halt'}")
    if active_breaker_names:
        reasons.append(f"Active circuit breakers: {', '.join(active_breaker_names)}")
    if impact.gross_after > 1.0 + 1e-9:
        breaches.append(f"Gross exposure {impact.gross_after:.2%} exceeds 100% cash-only cap")
    if not reliability.tradable:
        breaches.append(
            f"Data reliability {reliability.score:.1f} below threshold "
            f"{request.min_data_reliability:.1f}: "
            f"{'; '.join(reliability.reasons) or 'unreliable series'}"
        )
    for name, w in impact.single_name_breaches.items():
        breaches.append(f"Single-name breach: {name} at {w:.2%} > {request.max_single_name:.2%}")
    for sec, w in impact.sector_breaches.items():
        breaches.append(f"Sector breach: {sec} at {w:.2%} > {request.max_sector:.2%}")
    reasons.extend(breaches)

    risk_assessment = RiskAssessment(
        approved=(not halted) and (not active_breaker_names) and (not breaches),
        halted=halted,
        active_breakers=active_breaker_names,
        gross_after=impact.gross_after,
        max_gross=1.0,
        breaches=breaches,
        reasons=reasons,
    )

    uncertainty = (
        request.uncertainty_override
        if request.uncertainty_override is not None
        else regime.uncertainty
    )
    confidence = (
        request.confidence
        if request.confidence is not None
        else max(0.0, min(1.0, 1.0 - uncertainty))
    )
    cost_drag = abs(impact.delta_weight) * request.cost_bps / 10_000.0

    explanation_parts: list[str] = []
    action: DecisionAction
    if not shariah.allowed:
        action = "reject"
        explanation_parts.append(
            f"Rejected by Shariah gate ({shariah.status}): {shariah.rationale}"
        )
    elif not risk_assessment.approved:
        action = "reject"
        explanation_parts.append(f"Rejected by risk gate: {'; '.join(risk_assessment.reasons)}")
    elif uncertainty >= request.max_uncertainty:
        action = "do_nothing"
        explanation_parts.append(
            f"Held off due to high uncertainty ({uncertainty:.2f} >= {request.max_uncertainty:.2f})"
        )
    elif request.proposed_weight == 0.0:
        action = "do_nothing"
        explanation_parts.append("Proposed weight is 0%; no exposure requested.")
    else:
        action = "authorize"
        explanation_parts.append(
            f"Authorized {instrument} at {request.proposed_weight:.1%} via {request.strategy} "
            f"in {regime.dominant_regime} regime (uncertainty {uncertainty:.2f})."
        )

    evidence_refs = [
        f"regime:{instrument}:{regime.as_of.isoformat()}",
        f"shariah:{instrument}:{shariah.source}",
        f"strategy:{request.strategy}",
    ]
    for sig in request.supporting_signals:
        evidence_refs.append(f"signal:{sig.name}:{sig.symbol}:{sig.as_of.isoformat()}")

    decision = TradeDecision(
        id=uuid4(),
        as_of=decision_date,
        instrument=instrument,
        strategy=request.strategy,
        market_regime=regime,
        supporting_signals=request.supporting_signals,
        expected_distribution=distribution,
        confidence=confidence,
        uncertainty=uncertainty,
        portfolio_impact=impact,
        proposed_weight=request.proposed_weight,
        transaction_cost_bps=request.cost_bps,
        transaction_cost_drag=cost_drag,
        risk_assessment=risk_assessment,
        shariah_assessment=shariah,
        action=action,
        authorized=(action == "authorize"),
        explanation=" ".join(explanation_parts),
        evidence_refs=evidence_refs,
        data_reliability=reliability,
    )
    if request.persist:
        record_decision(connection, decision)
    return decision


def record_decision(connection: Connection, decision: TradeDecision) -> None:
    """Persist an immutable `TradeDecision` record to `platform.decisions`."""
    connection.execute(
        sa.insert(decisions).values(
            id=decision.id,
            as_of=decision.as_of,
            instrument=decision.instrument,
            strategy=decision.strategy,
            action=decision.action,
            authorized=decision.authorized,
            proposed_weight=decision.proposed_weight,
            payload=decision.model_dump(mode="json"),
        )
    )


def recent_decisions(connection: Connection, *, limit: int = 10) -> list[TradeDecision]:
    """Read the most recent persisted `TradeDecision` records."""
    rows = connection.execute(
        sa.select(decisions.c.payload)
        .order_by(decisions.c.created.desc(), decisions.c.id.desc())
        .limit(limit)
    ).all()
    return [TradeDecision.model_validate(row[0]) for row in rows]
