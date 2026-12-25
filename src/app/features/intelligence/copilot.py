"""Evidence-grounded Investment Intelligence Copilot backed solely by persisted Postgres state.

Classifies natural-language questions deterministically and answers strictly from retrieved
platform records (`platform.decisions`, `breakers`, `order_commands`, `model_drift`,
`compliance_verdicts`, `strategy_health`, `trading_state`, `arbiter_runs`). Never fabricates
missing records or ungrounded claims.
"""

from typing import Any, Literal

import sqlalchemy as sa
from pydantic import BaseModel, Field
from sqlalchemy.engine import Connection

from app.core.tables import compliance_verdicts, decisions, strategy_health
from app.features.intelligence import service

CopilotIntent = Literal[
    "why_entered",
    "why_rejected",
    "strategy_health",
    "portfolio_risk",
    "shariah_status",
    "summary",
]


class CopilotQuestion(BaseModel, frozen=True):
    """Structured question directed at persisted platform evidence."""

    question: str = Field(min_length=1, max_length=500)
    symbol: str | None = None
    limit: int = Field(default=10, ge=1, le=50)


class CopilotAnswer(BaseModel, frozen=True):
    """Strictly grounded answer paired with record citations and raw retrieved evidence."""

    question: str
    intent: CopilotIntent
    answer: str
    citations: list[str]
    evidence: dict[str, Any]


def classify_intent(question: str) -> CopilotIntent:
    """Route a user question to its evidence category using deterministic keyword rules."""
    text = question.lower()
    if any(k in text for k in ("shariah", "halal", "compliant", "purif")):
        return "shariah_status"
    if any(k in text for k in ("reject", "denied", "veto", "block", "refus")):
        return "why_rejected"
    if any(k in text for k in ("deteriorat", "drift", "health", "degrad")):
        return "strategy_health"
    if any(k in text for k in ("risk", "halt", "breaker", "drawdown", "exposure")):
        return "portfolio_risk"
    if any(k in text for k in ("enter", "position", "decision", "buy", "bought", "why did")):
        return "why_entered"
    return "summary"


def _symbol_decisions(
    connection: Connection, symbol: str | None, limit: int
) -> list[dict[str, Any]]:
    stmt = (
        sa.select(
            decisions.c.id,
            decisions.c.as_of,
            decisions.c.instrument,
            decisions.c.strategy,
            decisions.c.action,
            decisions.c.authorized,
            decisions.c.proposed_weight,
            decisions.c.payload,
        )
        .order_by(decisions.c.created.desc(), decisions.c.id.desc())
        .limit(limit)
    )
    if symbol is not None:
        stmt = stmt.where(decisions.c.instrument == symbol.upper())
    return [dict(row) for row in connection.execute(stmt).mappings()]


def _symbol_verdicts(
    connection: Connection, symbol: str | None, limit: int
) -> list[dict[str, Any]]:
    stmt = (
        sa.select(
            compliance_verdicts.c.symbol,
            compliance_verdicts.c.standard,
            compliance_verdicts.c.as_of,
            compliance_verdicts.c.status,
            compliance_verdicts.c.allowed,
            compliance_verdicts.c.rationale,
        )
        .order_by(compliance_verdicts.c.recorded_at.desc(), compliance_verdicts.c.id.desc())
        .limit(limit)
    )
    if symbol is not None:
        stmt = stmt.where(compliance_verdicts.c.symbol == symbol.upper())
    return [dict(row) for row in connection.execute(stmt).mappings()]


def _health_rows(connection: Connection, limit: int) -> list[dict[str, Any]]:
    stmt = (
        sa.select(
            strategy_health.c.subject,
            strategy_health.c.failure_type,
            strategy_health.c.factor,
            strategy_health.c.reason,
            strategy_health.c.updated,
        )
        .order_by(strategy_health.c.updated.desc())
        .limit(limit)
    )
    return [dict(row) for row in connection.execute(stmt).mappings()]


def answer_question(connection: Connection, req: CopilotQuestion) -> CopilotAnswer:
    """Answer `req.question` using only retrieved Postgres records and explicit citations."""
    intent = classify_intent(req.question)
    dossier = service.collect_evidence(connection, limit=req.limit)
    sym = req.symbol.upper() if req.symbol else None
    citations: list[str] = []
    evidence: dict[str, Any] = {}

    if intent == "shariah_status":
        rows = _symbol_verdicts(connection, sym, req.limit)
        evidence["verdicts"] = rows
        if not rows:
            target = f" for {sym}" if sym else ""
            answer = f"No Shariah compliance verdicts are recorded in Postgres{target}."
        else:
            parts = []
            for row in rows[:5]:
                as_of_s = str(row["as_of"])
                citations.append(f"verdict:{row['symbol']}:{as_of_s}")
                parts.append(
                    f"{row['symbol']} ({row['standard']}, {as_of_s}): "
                    f"{row['status']} (allowed={row['allowed']}) — {row['rationale']}"
                )
            answer = "Latest Shariah compliance verdicts: " + "; ".join(parts)

    elif intent == "why_rejected":
        rej_cmds = dossier.recent_rejections
        rej_decisions = [
            d for d in _symbol_decisions(connection, sym, req.limit) if d["action"] == "reject"
        ]
        evidence["rejected_commands"] = rej_cmds
        evidence["rejected_decisions"] = [
            {k: v for k, v in d.items() if k != "payload"} for d in rej_decisions
        ]
        parts = []
        for cmd in rej_cmds[:5]:
            citations.append(f"command:{cmd['id']}")
            parts.append(
                f"command {cmd['id']} ({cmd['kind']}, {cmd['status']}): "
                f"{cmd.get('error') or 'no error recorded'}"
            )
        for dec in rej_decisions[:5]:
            citations.append(f"decision:{dec['id']}")
            explanation = ""
            if isinstance(dec.get("payload"), dict):
                explanation = str(dec["payload"].get("explanation", ""))
            parts.append(
                f"decision {dec['instrument']} via {dec['strategy']} rejected: {explanation}"
            )
        answer = (
            "Recent rejections on record: " + "; ".join(parts)
            if parts
            else "No rejected commands or decisions are recorded."
        )

    elif intent == "strategy_health":
        health_items = _health_rows(connection, req.limit)
        drift_items = dossier.recent_drift
        evidence["strategy_health"] = health_items
        evidence["recent_drift"] = drift_items
        parts = []
        for item in health_items[:5]:
            citations.append(f"health:{item['subject']}")
            parts.append(
                f"{item['subject']} ({item['failure_type']}, factor={item['factor']:.2f}): "
                f"{item['reason']}"
            )
        for d in drift_items[:5]:
            citations.append(f"drift:{d['subject']}:{d['metric']}")
            parts.append(
                f"drift on {d['subject']} [{d['metric']}={d['value']}, "
                f"severity={d['drift_severity']}]: {d['detail']}"
            )
        answer = (
            "Strategy health and drift evidence: " + "; ".join(parts)
            if parts
            else "No strategy health issues or medium/high drift events are recorded."
        )

    elif intent == "portfolio_risk":
        evidence["halted"] = dossier.halted
        evidence["halt_reason"] = dossier.halt_reason
        evidence["active_breakers"] = dossier.active_breakers
        evidence["recent_arbiter"] = dossier.recent_arbiter
        parts = [f"trading_halted={dossier.halted}"]
        if dossier.halt_reason:
            parts.append(f"halt_reason={dossier.halt_reason}")
        if dossier.active_breakers:
            for b in dossier.active_breakers[:5]:
                citations.append(f"breaker:{b['name']}")
                parts.append(
                    f"breaker {b['name']} ({b['level']}, {b['state']}): "
                    f"{b.get('reason') or 'active'}"
                )
        else:
            parts.append("active_breakers=none")
        if dossier.recent_arbiter is not None:
            citations.append("arbiter:latest")
            parts.append(f"latest arbiter equity={dossier.recent_arbiter['equity']:.2f}")
        answer = "Current portfolio risk state: " + "; ".join(parts)

    elif intent == "why_entered":
        rows = _symbol_decisions(connection, sym, req.limit)
        evidence["decisions"] = [{k: v for k, v in d.items() if k != "payload"} for d in rows]
        if not rows:
            target = f" for {sym}" if sym else ""
            answer = f"No persisted TradeDecision records found{target}."
        else:
            parts = []
            for row in rows[:5]:
                citations.append(f"decision:{row['id']}")
                explanation = ""
                if isinstance(row.get("payload"), dict):
                    explanation = str(row["payload"].get("explanation", ""))
                parts.append(
                    f"{row['instrument']} ({row['action']}, weight={row['proposed_weight']:.1%}, "
                    f"strategy={row['strategy']}): {explanation}"
                )
            answer = "Recent decision records: " + "; ".join(parts)

    else:
        evidence["halted"] = dossier.halted
        evidence["active_breakers"] = len(dossier.active_breakers)
        evidence["recent_rejections"] = len(dossier.recent_rejections)
        evidence["recent_drift"] = len(dossier.recent_drift)
        evidence["recent_decisions"] = len(dossier.recent_decisions)
        evidence["recent_compliance_verdicts"] = len(dossier.recent_compliance_verdicts)
        for b in dossier.active_breakers[:3]:
            citations.append(f"breaker:{b['name']}")
        for d in dossier.recent_decisions[:3]:
            citations.append(f"decision:{d['id']}")
        answer = (
            f"System snapshot: halted={dossier.halted}, "
            f"active_breakers={len(dossier.active_breakers)}, "
            f"recent_rejections={len(dossier.recent_rejections)}, "
            f"recent_drift={len(dossier.recent_drift)}, "
            f"recent_decisions={len(dossier.recent_decisions)}, "
            f"recent_compliance_verdicts={len(dossier.recent_compliance_verdicts)}."
        )

    return CopilotAnswer(
        question=req.question,
        intent=intent,
        answer=answer,
        citations=citations,
        evidence=evidence,
    )
