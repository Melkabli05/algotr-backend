"""Read-only operational evidence; never an order authorization."""

from typing import Literal

from pydantic import BaseModel

from app.features.systematic.schemas import AutomationStatus


class Readiness(BaseModel):
    state: Literal["blocked", "degraded", "unknown"]
    reasons: list[str]
    authorization_verified: Literal[False] = False


def assess(status: AutomationStatus, broker_blocked: bool | None) -> Readiness:
    reasons = []
    if status.config.mode != "paper":
        reasons.append("Automation is not configured to submit orders")
    if status.halted:
        reasons.append(status.halted)
    if status.kill_state in ("defensive", "flatten"):
        reasons.append(f"Kill state: {status.kill_state}")
    if broker_blocked:
        reasons.append("Broker reports trading blocked")
    if reasons:
        return Readiness(state="blocked", reasons=reasons)
    if status.kill_state != "normal":
        return Readiness(state="degraded", reasons=[f"Kill state: {status.kill_state}"])
    return Readiness(
        state="unknown",
        reasons=[
            "Independent risk and Shariah authorization must be checked per decision",
            "Consolidated data freshness and reconciliation evidence not verified",
            *([] if broker_blocked is not None else ["Broker status unavailable"]),
        ],
    )
