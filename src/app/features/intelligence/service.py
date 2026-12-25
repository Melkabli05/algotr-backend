"""Quantitative Intelligence & Evidence-Grounded Diagnostics service."""

from typing import Any, Literal

import pandas as pd
import sqlalchemy as sa
from pydantic import BaseModel, Field
from sqlalchemy.engine import Connection

from app.core.tables import (
    arbiter_runs,
    breakers,
    compliance_verdicts,
    decisions,
    model_drift,
    order_commands,
    trading_state,
)
from app.quant import attribution, portfolio_engine, regime_engine
from app.quant.attribution import StressReport
from app.quant.portfolio_engine import SleeveAllocation
from app.quant.regime_engine import RegimeSnapshot


class AllocateRequest(BaseModel, frozen=True):
    strategies: list[str]
    method: Literal["hrp", "erc", "inverse_vol"] = "hrp"
    max_sleeve_weight: float = Field(default=0.60, gt=0.0, le=1.0)
    use_regime: bool = True
    benchmark: str = "SPUS"


class StressRequest(BaseModel, frozen=True):
    weights: dict[str, float]
    correlation_shock: float = Field(default=0.90, ge=-1.0, le=1.0)


class EvidenceDossier(BaseModel, frozen=True):
    """Strictly factual snapshot retrieved from Postgres for explainability and diagnostics."""

    halted: bool
    halt_reason: str | None
    active_breakers: list[dict[str, Any]]
    recent_rejections: list[dict[str, Any]]
    recent_drift: list[dict[str, Any]]
    recent_arbiter: dict[str, Any] | None
    recent_compliance_verdicts: list[dict[str, Any]]
    recent_decisions: list[dict[str, Any]] = Field(default_factory=list)


def regime_for(symbol: str, closes: pd.DataFrame) -> RegimeSnapshot:
    """Compute a strictly causal `RegimeSnapshot` for `symbol` from daily closes."""
    key = symbol.upper()
    if key not in closes.columns:
        raise ValueError(f"No close series available for {key}")
    return regime_engine.detect_regime(closes[key])


def allocate_for(
    request: AllocateRequest,
    strategy_returns: pd.DataFrame,
    benchmark_closes: pd.Series | None = None,
) -> SleeveAllocation:
    """Allocate capital across strategy sleeves, optionally conditioned on benchmark regime."""
    regime: RegimeSnapshot | None = None
    if request.use_regime and benchmark_closes is not None and not benchmark_closes.empty:
        regime = regime_engine.detect_regime(benchmark_closes)
    return portfolio_engine.allocate_sleeves(
        strategy_returns,
        method=request.method,
        max_sleeve_weight=request.max_sleeve_weight,
        regime=regime,
    )


def stress_for(request: StressRequest, closes: pd.DataFrame) -> StressReport:
    """Run shock and correlation-breakdown stress tests on `request.weights`."""
    if not request.weights:
        raise ValueError("weights must not be empty")
    asset_returns = closes.pct_change().dropna(how="all")
    return attribution.stress_test(
        request.weights,
        asset_returns,
        correlation_shock=request.correlation_shock,
    )


def collect_evidence(connection: Connection, *, limit: int = 10) -> EvidenceDossier:
    """Assemble a read-only diagnostic dossier from persisted platform state."""
    state_row = connection.execute(
        sa.select(trading_state.c.halted, trading_state.c.reason)
    ).one_or_none()
    halted = bool(state_row.halted) if state_row is not None else False
    halt_reason = str(state_row.reason) if state_row is not None and state_row.reason else None

    breaker_rows = connection.execute(
        sa.select(
            breakers.c.name,
            breakers.c.level,
            breakers.c.state,
            breakers.c.reason,
            breakers.c.trips,
            breakers.c.updated,
        )
        .where(breakers.c.state != "closed")
        .order_by(breakers.c.updated.desc())
        .limit(limit)
    ).mappings()
    active_breakers: list[dict[str, Any]] = [dict(row) for row in breaker_rows]

    rejection_rows = connection.execute(
        sa.select(
            order_commands.c.id,
            order_commands.c.created,
            order_commands.c.kind,
            order_commands.c.source,
            order_commands.c.status,
            order_commands.c.error,
        )
        .where(order_commands.c.status.in_(("denied", "failed")))
        .order_by(order_commands.c.created.desc())
        .limit(limit)
    ).mappings()
    recent_rejections: list[dict[str, Any]] = [dict(row) for row in rejection_rows]

    drift_rows = connection.execute(
        sa.select(
            model_drift.c.time,
            model_drift.c.subject,
            model_drift.c.kind,
            model_drift.c.metric,
            model_drift.c.value,
            model_drift.c.threshold,
            model_drift.c.drift_severity,
            model_drift.c.detail,
        )
        .where(model_drift.c.drift_severity.in_(("medium", "high")))
        .order_by(model_drift.c.time.desc())
        .limit(limit)
    ).mappings()
    recent_drift: list[dict[str, Any]] = [dict(row) for row in drift_rows]

    arbiter_row = (
        connection.execute(
            sa.select(
                arbiter_runs.c.time,
                arbiter_runs.c.equity,
                arbiter_runs.c.weights,
                arbiter_runs.c.notes,
                arbiter_runs.c.orders,
                arbiter_runs.c.detail,
            )
            .order_by(arbiter_runs.c.id.desc())
            .limit(1)
        )
        .mappings()
        .one_or_none()
    )
    recent_arbiter: dict[str, Any] | None = dict(arbiter_row) if arbiter_row is not None else None

    verdict_rows = connection.execute(
        sa.select(
            compliance_verdicts.c.symbol,
            compliance_verdicts.c.standard,
            compliance_verdicts.c.as_of,
            compliance_verdicts.c.recorded_at,
            compliance_verdicts.c.status,
            compliance_verdicts.c.allowed,
            compliance_verdicts.c.min_headroom,
            compliance_verdicts.c.source,
            compliance_verdicts.c.rationale,
        )
        .order_by(compliance_verdicts.c.recorded_at.desc(), compliance_verdicts.c.id.desc())
        .limit(limit)
    ).mappings()
    recent_verdicts: list[dict[str, Any]] = [dict(row) for row in verdict_rows]

    decision_rows = connection.execute(
        sa.select(
            decisions.c.id,
            decisions.c.created,
            decisions.c.as_of,
            decisions.c.instrument,
            decisions.c.strategy,
            decisions.c.action,
            decisions.c.authorized,
            decisions.c.proposed_weight,
        )
        .order_by(decisions.c.created.desc(), decisions.c.id.desc())
        .limit(limit)
    ).mappings()
    recent_decisions_list: list[dict[str, Any]] = [dict(row) for row in decision_rows]

    return EvidenceDossier(
        halted=halted,
        halt_reason=halt_reason,
        active_breakers=active_breakers,
        recent_rejections=recent_rejections,
        recent_drift=recent_drift,
        recent_arbiter=recent_arbiter,
        recent_compliance_verdicts=recent_verdicts,
        recent_decisions=recent_decisions_list,
    )
