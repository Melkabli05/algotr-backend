"""Append-only bi-temporal repository for `platform.compliance_verdicts`."""

from datetime import date

import sqlalchemy as sa
from sqlalchemy.engine import Connection, Row

from app.core.tables import compliance_verdicts
from app.features.compliance.standards import ShariahVerdict, StandardName


def _ratio(verdict: ShariahVerdict, name: str) -> float | None:
    for check in verdict.ratios:
        if check.name == name:
            return check.value
    return None


def record_verdict(
    connection: Connection,
    verdict: ShariahVerdict,
    *,
    source: str,
) -> int:
    """Append an immutable Shariah verdict row and return its generated ID."""
    rationale = "; ".join(verdict.reasons) if verdict.reasons else "All checks passed"
    result = connection.execute(
        sa.insert(compliance_verdicts)
        .values(
            symbol=verdict.symbol.upper(),
            standard=verdict.standard,
            as_of=verdict.as_of,
            status=verdict.status,
            allowed=verdict.allowed,
            business_passed=verdict.business_passed,
            debt_ratio=_ratio(verdict, "debt"),
            cash_ratio=_ratio(verdict, "cash_and_interest"),
            receivables_ratio=_ratio(verdict, "receivables"),
            impure_income_ratio=_ratio(verdict, "impure_income"),
            min_headroom=verdict.min_headroom,
            source=source,
            rationale=rationale,
        )
        .returning(compliance_verdicts.c.id)
    )
    return int(result.scalar_one())


def verdict_as_of(
    connection: Connection,
    symbol: str,
    standard: StandardName,
    as_of: date,
) -> Row[object] | None:
    """Return the latest verdict effective on or before `as_of` (point-in-time safe)."""
    return connection.execute(
        sa.select(compliance_verdicts)
        .where(
            compliance_verdicts.c.symbol == symbol.upper(),
            compliance_verdicts.c.standard == standard,
            compliance_verdicts.c.as_of <= as_of,
        )
        .order_by(compliance_verdicts.c.as_of.desc(), compliance_verdicts.c.recorded_at.desc())
        .limit(1)
    ).one_or_none()
