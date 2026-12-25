from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from app.core.broker import Trading
from app.core.compliance import Screening, ShariahScreen
from app.core.database import transaction
from app.core.types import Symbol
from app.features.compliance import service, standards
from app.features.compliance.service import (
    EvaluateRequest,
    HeldImpact,
    HeldScreening,
    ShariahAuditReport,
    VerdictRecord,
)
from app.features.compliance.standards import (
    FundamentalsSnapshot,
    MethodologyComparison,
    ShariahVerdict,
    StandardName,
)

router = APIRouter(prefix="/compliance", tags=["compliance"])


def get_screen(request: Request) -> ShariahScreen:
    screen: ShariahScreen = request.app.state.scanner
    return screen


Screen = Annotated[ShariahScreen, Depends(get_screen)]


@router.get("/screen/{symbol:path}")
def read_screening(screen: Screen, symbol: Symbol) -> Screening:
    """Whether `symbol` may be bought under the Shariah screen, and why."""
    return screen.screen(symbol)


@router.get("/holdings")
def read_holdings(trading: Trading, screen: Screen) -> list[HeldScreening]:
    """Every position with today's verdict, so a name that left the lists can be sold."""
    return service.holdings(trading, screen)


@router.get("/universe")
def read_universe(screen: Screen) -> list[Screening]:
    """Every name on a current Shariah list with its verdict."""
    return [screen.screen(symbol) for symbol in screen.listed()]


@router.post("/evaluate")
def evaluate_snapshot(request: EvaluateRequest) -> ShariahVerdict:
    """Evaluate a fundamentals snapshot against a Shariah rulebook and record the verdict."""
    with transaction() as connection:
        return service.evaluate_and_record(connection, request)


@router.get("/verdicts/{symbol:path}")
def read_verdicts(
    symbol: Symbol,
    standard: StandardName | None = None,
    as_of: date | None = None,
    limit: int = Query(default=20, ge=1, le=200),
) -> list[VerdictRecord]:
    """Read immutable bi-temporal Shariah verdict history for `symbol`."""
    with transaction() as connection:
        return service.verdict_history(
            connection, symbol, standard=standard, as_of=as_of, limit=limit
        )


@router.get("/impact")
def read_impact(
    trading: Trading,
    standard: StandardName = "AAOIFI_21",
    as_of: date | None = None,
) -> list[HeldImpact]:
    """Assess held positions against their bi-temporal Shariah verdicts and required actions."""
    with transaction() as connection:
        return service.portfolio_impact(connection, trading, standard=standard, as_of=as_of)


@router.post("/compare")
def compare_methodologies(snapshot: FundamentalsSnapshot) -> MethodologyComparison:
    """Compare a fundamentals snapshot across AAOIFI 21, DJIM, S&P Shariah, and MSCI Islamic."""
    return standards.compare_standards(snapshot)


@router.get("/audit-report")
def read_audit_report(
    standard: StandardName = "AAOIFI_21",
    limit: int = Query(default=100, ge=1, le=500),
) -> ShariahAuditReport:
    """Generate a downloadable Shariah compliance audit report summarizing latest verdicts."""
    with transaction() as connection:
        return service.audit_report(connection, standard=standard, limit=limit)
