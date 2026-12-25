"""Permissioned Role-Scoped AI Intelligence Agents with strict deterministic authority bounds.

Enforces least-privilege role capabilities so no AI agent can ever place unrestricted orders.
All factual answers are grounded solely in persisted Postgres records via `copilot`.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy.engine import Connection

from app.features.intelligence import copilot
from app.features.intelligence.copilot import CopilotQuestion

AgentRole = Literal[
    "research",
    "market_analyst",
    "strategy_analyst",
    "portfolio_analyst",
    "risk_supervisor",
    "compliance_analyst",
    "operations",
]

AgentAction = Literal[
    "read_evidence",
    "run_research",
    "recommend_allocation",
    "veto_execution",
    "flag_compliance",
    "inspect_operations",
    "place_unrestricted_order",
]

ROLE_PERMISSIONS: dict[AgentRole, frozenset[AgentAction]] = {
    "research": frozenset({"read_evidence", "run_research"}),
    "market_analyst": frozenset({"read_evidence"}),
    "strategy_analyst": frozenset({"read_evidence", "run_research"}),
    "portfolio_analyst": frozenset({"read_evidence", "recommend_allocation"}),
    "risk_supervisor": frozenset({"read_evidence", "veto_execution"}),
    "compliance_analyst": frozenset({"read_evidence", "flag_compliance"}),
    "operations": frozenset({"read_evidence", "inspect_operations"}),
}


class RoleDispatchRequest(BaseModel, frozen=True):
    """Request to invoke a specialized intelligence agent for a bounded action."""

    role: AgentRole
    action: AgentAction
    question: str = Field(min_length=1, max_length=500)
    symbol: str | None = None
    limit: int = Field(default=10, ge=1, le=50)


class RoleDispatchResult(BaseModel, frozen=True):
    """Outcome of a permission-checked role-scoped agent invocation."""

    role: AgentRole
    action: AgentAction
    permitted: bool
    reason: str
    answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    evidence: dict[str, Any] = Field(default_factory=dict)


def authorize_role_action(role: AgentRole, action: AgentAction) -> tuple[bool, str]:
    """Check whether `role` is explicitly authorized to perform `action`."""
    if action == "place_unrestricted_order":
        return False, "No AI agent role may place unrestricted orders."
    allowed = ROLE_PERMISSIONS.get(role, frozenset())
    if action not in allowed:
        return False, f"Role '{role}' is not authorized to perform '{action}'."
    return True, f"Role '{role}' authorized for '{action}'."


def dispatch_agent(connection: Connection, request: RoleDispatchRequest) -> RoleDispatchResult:
    """Enforce role permissions and answer strictly from persisted platform evidence."""
    permitted, reason = authorize_role_action(request.role, request.action)
    if not permitted:
        return RoleDispatchResult(
            role=request.role,
            action=request.action,
            permitted=False,
            reason=reason,
        )
    response = copilot.answer_question(
        connection,
        CopilotQuestion(
            question=request.question,
            symbol=request.symbol,
            limit=request.limit,
        ),
    )
    return RoleDispatchResult(
        role=request.role,
        action=request.action,
        permitted=True,
        reason=reason,
        answer=response.answer,
        citations=response.citations,
        evidence=response.evidence,
    )
