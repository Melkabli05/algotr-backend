"""Historical earnings-surprise events from EODHD Fundamentals/Earnings.History."""

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel


class EarningsSurprise(BaseModel, frozen=True):
    symbol: str
    fiscal_period: date
    report_date: date
    available_at: datetime
    actual_eps: float
    consensus_eps: float
    surprise: float
    surprise_percent: float | None
    session: str
    source: str = "eodhd"


def parse_history(symbol: str, payload: Mapping[str, Any]) -> list[EarningsSurprise]:
    """Parse only reported events with both EPS values and a known release session."""
    earnings = payload.get("Earnings") or {}
    history = earnings.get("History") or {}
    if isinstance(history, Mapping):
        rows: Sequence[Any] = list(history.values())
    elif isinstance(history, list):
        rows = history
    else:
        return []

    found: list[EarningsSurprise] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        try:
            fiscal_period = date.fromisoformat(str(row.get("date")))
            report_date = date.fromisoformat(str(row.get("reportDate")))
            actual = float(row["epsActual"])
            estimate = float(row["epsEstimate"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(value == value and abs(value) != float("inf") for value in (actual, estimate)):
            continue
        session_raw = str(row.get("beforeAfterMarket") or "").strip().lower()
        if session_raw == "beforemarket":
            session, release_time = "before_market", time(9, 30)
        elif session_raw == "aftermarket":
            # Exact release time is not supplied. Use end-of-day ET so the event cannot
            # be treated as known before the after-close announcement actually occurred.
            session, release_time = "after_market", time(23, 59, 59)
        else:
            # A date without a release session cannot safely be aligned to daily bars.
            continue
        available = datetime.combine(report_date, release_time, tzinfo=ZoneInfo("America/New_York"))
        surprise = actual - estimate
        found.append(
            EarningsSurprise(
                symbol=symbol.upper(),
                fiscal_period=fiscal_period,
                report_date=report_date,
                available_at=available.astimezone(UTC),
                actual_eps=actual,
                consensus_eps=estimate,
                surprise=surprise,
                surprise_percent=(surprise / estimate if estimate != 0 else None),
                session=session,
            )
        )
    return sorted(found, key=lambda event: (event.report_date, event.fiscal_period))
