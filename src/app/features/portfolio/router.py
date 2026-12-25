import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request, Response, status

from app.core import audit
from app.core.broker import Trading
from app.core.database import transaction
from app.core.settings import Settings, get_settings
from app.core.types import Symbol
from app.features.portfolio import service
from app.features.portfolio.schemas import Account, EquityPoint, Period, Position

router = APIRouter(tags=["portfolio"])
logger = logging.getLogger(__name__)


def _audit_close(request: Request, symbol: str, command_id: str) -> None:
    """Record position close attempts in the hash-chained audit trail without blocking execution."""
    try:
        shared: audit.AuditStore | None = getattr(request.app.state, "audit", None)
        log = shared or audit.AuditLog(audit.AUDIT_PATH)
        log.record(
            "order",
            {
                "action": "close-position",
                "request": {"symbol": symbol},
                "outcome": "accepted",
                "reason": None,
                "result": {"id": command_id, "status": "pending_new"},
            },
        )
    except Exception:
        logger.exception("Could not write the close-position audit entry")


@router.get("/account")
def read_account(trading: Trading, settings: Annotated[Settings, Depends(get_settings)]) -> Account:
    """Account summary; a successful response also means Alpaca is reachable and authenticated."""
    return service.get_account(trading, settings.alpaca_paper)


@router.get("/positions")
def read_positions(trading: Trading) -> list[Position]:
    return service.list_positions(trading)


@router.delete("/positions/{symbol:path}", status_code=status.HTTP_204_NO_CONTENT)
def delete_position(request: Request, symbol: Annotated[Symbol, Path()]) -> Response:
    """Queue a position close through the trading node so open orders are canceled and audited."""
    with transaction() as connection:
        command = service.close_position(connection, symbol)
    _audit_close(request, symbol, command.client_order_id or str(command.id))
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/portfolio/history")
def read_equity_history(trading: Trading, period: Period = "1M") -> list[EquityPoint]:
    return service.get_equity_history(trading, period)
