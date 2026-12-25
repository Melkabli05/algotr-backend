"""Adapters converting EODHD and SEC EDGAR XBRL fundamentals into Shariah snapshots."""

from collections.abc import Mapping
from datetime import date
from typing import Any

from sqlalchemy.engine import Connection

from app.features.compliance import standards, verdicts
from app.features.compliance.standards import (
    FundamentalsSnapshot,
    ShariahVerdict,
    StandardName,
)

SECTOR_ACTIVITY_MAP: dict[str, str] = {
    "financial services": "conventional_finance",
    "banks": "conventional_finance",
    "insurance": "conventional_insurance",
    "tobacco": "tobacco",
    "beverages - brewers": "alcohol",
    "beverages - wineries & distilleries": "alcohol",
    "gambling": "gambling",
    "resorts & casinos": "gambling",
    "aerospace & defense": "weapons",
}


def _num(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    return parsed if parsed >= 0.0 else 0.0


def _latest_period(section: Mapping[str, Any]) -> dict[str, Any]:
    if not section:
        return {}
    key = max(section.keys())
    row = section[key]
    return dict(row) if isinstance(row, Mapping) else {}


def _activities_from_general(general: Mapping[str, Any]) -> frozenset[str]:
    found: set[str] = set()
    for field in ("Sector", "Industry", "GicSector", "GicIndustry"):
        raw = str(general.get(field) or "").strip().lower()
        mapped = SECTOR_ACTIVITY_MAP.get(raw)
        if mapped:
            found.add(mapped)
    return frozenset(found)


def from_eodhd(
    symbol: str,
    payload: Mapping[str, Any],
    *,
    as_of: date,
    standard: StandardName = "AAOIFI_21",
) -> FundamentalsSnapshot:
    """Build a `FundamentalsSnapshot` from an EODHD fundamentals JSON response."""
    general = payload.get("General") or {}
    highlights = payload.get("Highlights") or {}
    financials = payload.get("Financials") or {}
    balance = _latest_period((financials.get("Balance_Sheet") or {}).get("quarterly") or {})
    income = _latest_period((financials.get("Income_Statement") or {}).get("quarterly") or {})

    debt = _num(balance.get("shortLongTermDebtTotal")) or (
        _num(balance.get("shortTermDebt")) + _num(balance.get("longTermDebt"))
    )
    cash = _num(balance.get("cashAndShortTermInvestments")) or _num(balance.get("cash"))
    receivables = _num(balance.get("netReceivables"))
    revenue = _num(income.get("totalRevenue")) or _num(highlights.get("RevenueTTM"))
    impure_income = _num(income.get("interestIncome"))

    if standard == "MSCI_ISLAMIC":
        denominator = _num(balance.get("totalAssets"))
    else:
        denominator = _num(highlights.get("MarketCapitalization"))

    if denominator <= 0.0:
        raise ValueError(f"{symbol}: missing positive denominator for {standard} screening")

    return FundamentalsSnapshot(
        symbol=symbol.upper(),
        as_of=as_of,
        total_revenue=revenue,
        impure_income=impure_income,
        interest_bearing_debt=debt,
        cash_and_interest_securities=cash,
        accounts_receivable=receivables,
        denominator_value=denominator,
        activities=_activities_from_general(general),
    )


def _latest_xbrl_usd(us_gaap: Mapping[str, Any], *tags: str, as_of: date) -> float:
    for tag in tags:
        node = us_gaap.get(tag)
        if not isinstance(node, Mapping):
            continue
        usd = (node.get("units") or {}).get("USD") or []
        eligible = [
            item
            for item in usd
            if isinstance(item, Mapping)
            and isinstance(item.get("end"), str)
            and isinstance(item.get("filed"), str)
            and date.fromisoformat(item["end"]) <= as_of
            and date.fromisoformat(item["filed"]) <= as_of
        ]
        if eligible:
            latest = max(eligible, key=lambda item: (str(item["end"]), str(item["filed"])))
            return _num(latest.get("val"))
    return 0.0


def from_edgar_companyfacts(
    symbol: str,
    companyfacts: Mapping[str, Any],
    *,
    market_cap: float | None = None,
    as_of: date,
    standard: StandardName = "AAOIFI_21",
    activities: frozenset[str] = frozenset(),
) -> FundamentalsSnapshot:
    """Build a point-in-time `FundamentalsSnapshot` from SEC EDGAR XBRL CompanyFacts JSON."""
    us_gaap = (companyfacts.get("facts") or {}).get("us-gaap") or {}
    debt = _latest_xbrl_usd(
        us_gaap,
        "DebtLongtermAndShorttermCombinedAmount",
        "LongTermDebt",
        as_of=as_of,
    )
    cash = _latest_xbrl_usd(
        us_gaap,
        "CashCashEquivalentsAndShortTermInvestments",
        "CashAndCashEquivalentsAtCarryingValue",
        as_of=as_of,
    )
    receivables = _latest_xbrl_usd(us_gaap, "AccountsReceivableNetCurrent", as_of=as_of)
    revenue = _latest_xbrl_usd(
        us_gaap,
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        as_of=as_of,
    )
    impure_income = _latest_xbrl_usd(
        us_gaap,
        "InterestAndDividendIncomeOperating",
        "InvestmentIncomeInterest",
        as_of=as_of,
    )
    total_assets = _latest_xbrl_usd(us_gaap, "Assets", as_of=as_of)
    denominator = total_assets if standard == "MSCI_ISLAMIC" else _num(market_cap)
    if denominator <= 0.0:
        raise ValueError(f"{symbol}: missing positive denominator for {standard} screening")

    return FundamentalsSnapshot(
        symbol=symbol.upper(),
        as_of=as_of,
        total_revenue=revenue,
        impure_income=impure_income,
        interest_bearing_debt=debt,
        cash_and_interest_securities=cash,
        accounts_receivable=receivables,
        denominator_value=denominator,
        activities=activities,
    )


def screen_and_record(
    connection: Connection,
    snapshot: FundamentalsSnapshot,
    *,
    standard: StandardName = "AAOIFI_21",
    source: str,
) -> tuple[ShariahVerdict, int]:
    """Evaluate a fundamentals snapshot and persist an immutable bi-temporal verdict row."""
    verdict = standards.evaluate(snapshot, standard)
    row_id = verdicts.record_verdict(connection, verdict, source=source)
    return verdict, row_id
