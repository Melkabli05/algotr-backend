"""Consolidated read-only operational evidence; never an order authorization."""

from datetime import UTC, datetime, timedelta
from typing import Literal

import sqlalchemy as sa
from pydantic import BaseModel
from sqlalchemy.engine import Connection

from app.bridge import node_state
from app.core import breakers, data_quality, registry
from app.core.tables import compliance, compliance_verdicts, daily_bars, strategies, trading_state
from app.features.models import health
from app.features.systematic.schemas import AutomationStatus

CheckState = Literal["clear", "blocked", "degraded", "unknown"]


class ReadinessCheck(BaseModel):
    name: str
    state: CheckState
    detail: str


class Readiness(BaseModel):
    state: Literal["blocked", "degraded", "unknown"]
    reasons: list[str]
    checks: list[ReadinessCheck] = []
    checked_at: datetime
    authorization_verified: Literal[False] = False


def check(name: str, state: CheckState, detail: str) -> ReadinessCheck:
    return ReadinessCheck(name=name, state=state, detail=detail)


def database_checks(
    connection: Connection, symbols: set[str], now: datetime
) -> list[ReadinessCheck]:
    node = node_state.health(connection, now)
    stopped = breakers.stopped(connection)
    halted = connection.execute(sa.select(trading_state.c.halted)).scalar_one_or_none()
    active = [item.name for item in breakers.read(connection).values() if item.state != "closed"]
    paused = breakers.paused(connection)
    current = health.read(connection, now)
    unhealthy = [name for name, item in current.items() if item.failure_type != "none"]
    deployed = [
        item for item in registry.listed(connection) if item.deployment_stage == "production"
    ]
    stages = list(connection.execute(sa.select(strategies.c.name, strategies.c.stage)))
    checks = [
        check(
            "Trading node",
            "clear" if node.up and node.mode == "paper" else "blocked",
            f"{node.state}; environment: {node.mode or 'unknown'}",
        ),
        check(
            "Independent breakers",
            "blocked" if stopped or halted else "degraded" if active or paused else "clear",
            stopped
            or (
                "Trading state halted"
                if halted
                else ", ".join([*active, *paused]) or "No active breaker reported"
            ),
        ),
        check(
            "Model drift",
            "blocked"
            if health.blocked(current)
            else "degraded"
            if unhealthy
            else "clear"
            if current
            else "unknown",
            ", ".join(unhealthy)
            or ("Recent monitored subjects measured" if current else "No fresh drift observations"),
        ),
        check(
            "Model registry",
            "unknown" if not deployed else "clear",
            f"{len(deployed)} registered production model(s); forward eligibility is separate",
        ),
        check(
            "Strategy lifecycle",
            "clear" if any(row.stage in ("canary", "live") for row in stages) else "unknown",
            ", ".join(f"{row.name}: {row.stage}" for row in stages) or "No lifecycle records",
        ),
    ]
    missing, flagged, denied, unverified = [], [], [], []
    for symbol in sorted(symbols):
        expected = data_quality.last_finished(symbol, now)
        bar = connection.execute(
            sa.select(daily_bars)
            .where(daily_bars.c.symbol == symbol, daily_bars.c.session <= (expected or now.date()))
            .order_by(daily_bars.c.session.desc())
            .limit(1)
        ).one_or_none()
        if (
            bar is None
            or expected is None
            or bar.session < expected
            or bar.updated < now - timedelta(hours=2)
        ):
            missing.append(symbol)
        elif bar.quality_flags or bar.close is None or bar.close <= 0:
            flagged.append(symbol)
        verdict = connection.execute(
            sa.select(compliance_verdicts)
            .where(
                compliance_verdicts.c.symbol == symbol,
                compliance_verdicts.c.standard == "AAOIFI_21",
                compliance_verdicts.c.as_of <= now.date(),
                compliance_verdicts.c.recorded_at <= now,
            )
            .order_by(
                compliance_verdicts.c.as_of.desc(),
                compliance_verdicts.c.recorded_at.desc(),
                compliance_verdicts.c.id.desc(),
            )
            .limit(1)
        ).one_or_none()
        legacy = connection.execute(
            sa.select(compliance).where(compliance.c.symbol == symbol)
        ).one_or_none()
        if (verdict is not None and not verdict.allowed) or (
            legacy is not None and not legacy.allowed
        ):
            denied.append(symbol)
        elif verdict is None:
            unverified.append(symbol)
    checks.append(
        check(
            "Market data",
            "blocked" if flagged else "unknown" if missing or not symbols else "clear",
            "; ".join(
                filter(
                    None,
                    [
                        "Missing/stale: " + ", ".join(missing) if missing else "",
                        "Flagged: " + ", ".join(flagged) if flagged else "",
                    ],
                )
            )
            or ("Recent completed daily bars present" if symbols else "No configured symbols"),
        )
    )
    checks.append(
        check(
            "Shariah evidence",
            "blocked" if denied else "unknown" if unverified or not symbols else "clear",
            "; ".join(
                filter(
                    None,
                    [
                        "Denied: " + ", ".join(denied) if denied else "",
                        "No current verdict: " + ", ".join(unverified) if unverified else "",
                    ],
                )
            )
            or (
                "Recorded eligibility only; per-order screening remains mandatory"
                if symbols
                else "No configured symbols"
            ),
        )
    )
    return checks


def assess(
    status: AutomationStatus,
    broker_blocked: bool | None,
    extra: list[ReadinessCheck] | None = None,
    now: datetime | None = None,
) -> Readiness:
    checks = [
        check(
            "Automation mode",
            "clear" if status.config.mode == "paper" else "blocked",
            status.config.mode,
        ),
        check(
            "Automation halt",
            "blocked" if status.halted else "clear",
            status.halted or "No halt reported",
        ),
        check(
            "Drawdown protection",
            "blocked"
            if status.kill_state in ("defensive", "flatten")
            else "clear"
            if status.kill_state == "normal"
            else "degraded",
            status.kill_state,
        ),
        check(
            "Broker restriction",
            "unknown" if broker_blocked is None else "blocked" if broker_blocked else "clear",
            "Broker status unavailable"
            if broker_blocked is None
            else "Trading blocked"
            if broker_blocked
            else "No restriction reported",
        ),
        *(extra or []),
        check(
            "Order authorization",
            "unknown",
            "Independent cash, long-only, Shariah and risk checks are required for each order",
        ),
    ]
    state: Literal["blocked", "degraded", "unknown"] = (
        "blocked"
        if any(item.state == "blocked" for item in checks)
        else "degraded"
        if any(item.state == "degraded" for item in checks)
        else "unknown"
    )
    return Readiness(
        state=state,
        reasons=[f"{item.name}: {item.detail}" for item in checks if item.state != "clear"],
        checks=checks,
        checked_at=now or datetime.now(UTC),
    )
