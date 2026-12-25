"""Point-in-time fundamental feature extraction from SEC CompanyFacts.

SEC facts are usable only after their filing date. This module deliberately returns
missing values for absent facts rather than manufacturing zeroes or carrying future data
backwards. It does not solve historical universe membership or delisted-security coverage.
"""

from calendar import monthrange
from collections.abc import Mapping
from datetime import date
from typing import Any

from pydantic import BaseModel


class QualitySnapshot(BaseModel, frozen=True):
    symbol: str
    as_of: date
    latest_filing_date: date
    gross_profit_to_assets: float | None
    operating_profitability: float | None
    return_on_assets: float | None
    asset_growth: float | None
    cash_flow_to_assets: float | None
    source: str = "sec_edgar_companyfacts"


def _facts(companyfacts: Mapping[str, Any], *tags: str) -> list[dict[str, Any]]:
    gaap = (companyfacts.get("facts") or {}).get("us-gaap") or {}
    found: list[dict[str, Any]] = []
    for tag in tags:
        node = gaap.get(tag)
        if not isinstance(node, Mapping):
            continue
        units = node.get("units") or {}
        for rows in units.values():
            if isinstance(rows, list):
                found.extend(row for row in rows if isinstance(row, dict))
        if found:
            break
    return found


def _eligible(
    rows: list[dict[str, Any]], *, as_of: date, annual: bool, instant: bool = False
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        end = row.get("end")
        filed = row.get("filed")
        if not isinstance(end, str) or not isinstance(filed, str):
            continue
        try:
            end_date, filed_date = date.fromisoformat(end), date.fromisoformat(filed)
        except ValueError:
            continue
        if end_date > as_of or filed_date > as_of:
            continue
        if instant:
            if row.get("start") is None:
                result.append(row)
            continue
        start = row.get("start")
        if not isinstance(start, str):
            continue
        try:
            days = (end_date - date.fromisoformat(start)).days
        except ValueError:
            continue
        if annual and 330 <= days <= 400:
            result.append(row)
    return result


def _latest(
    companyfacts: Mapping[str, Any],
    tags: tuple[str, ...],
    *,
    as_of: date,
    annual: bool,
    instant: bool = False,
    end_before: date | None = None,
) -> tuple[float, date, date] | None:
    rows = _eligible(_facts(companyfacts, *tags), as_of=as_of, annual=annual, instant=instant)
    if end_before is not None:
        rows = [row for row in rows if date.fromisoformat(str(row["end"])) <= end_before]
    if not rows:
        return None
    # Prefer the most recently reported fiscal period; among amendments use the last
    # filing actually available at the requested historical cutoff.
    row = max(
        rows, key=lambda item: (str(item["end"]), str(item["filed"]), str(item.get("accn", "")))
    )
    try:
        value = float(row["val"])
        if value != value or abs(value) == float("inf"):
            return None
        return value, date.fromisoformat(str(row["end"])), date.fromisoformat(str(row["filed"]))
    except (KeyError, TypeError, ValueError):
        return None


def build_quality_snapshot(
    symbol: str, companyfacts: Mapping[str, Any], *, as_of: date
) -> QualitySnapshot:
    """Build annual quality ratios using only facts filed on or before ``as_of``."""
    assets = _latest(companyfacts, ("Assets",), as_of=as_of, annual=False, instant=True)
    prior_assets = None
    if assets is not None:
        current_period = assets[1]
        prior_period_cutoff = date(
            current_period.year - 1,
            current_period.month,
            min(
                current_period.day,
                monthrange(current_period.year - 1, current_period.month)[1],
            ),
        )
        prior_assets = _latest(
            companyfacts,
            ("Assets",),
            as_of=as_of,
            annual=False,
            instant=True,
            end_before=prior_period_cutoff,
        )
    gross_profit = _latest(
        companyfacts,
        ("GrossProfit",),
        as_of=as_of,
        annual=True,
    )
    operating_income = _latest(
        companyfacts,
        ("OperatingIncomeLoss",),
        as_of=as_of,
        annual=True,
    )
    net_income = _latest(
        companyfacts,
        ("NetIncomeLoss",),
        as_of=as_of,
        annual=True,
    )
    operating_cash_flow = _latest(
        companyfacts,
        ("NetCashProvidedByUsedInOperatingActivities",),
        as_of=as_of,
        annual=True,
    )

    if assets is None:
        raise ValueError(f"{symbol}: no SEC assets fact filed by {as_of}")
    asset_value, asset_period, asset_filed = assets
    if asset_value <= 0:
        raise ValueError(f"{symbol}: SEC assets are not positive at {asset_period}")

    def ratio(item: tuple[float, date, date] | None) -> float | None:
        return None if item is None else item[0] / asset_value

    growth = None
    if prior_assets is not None and prior_assets[0] > 0:
        growth = asset_value / prior_assets[0] - 1.0

    filing_dates = [asset_filed]
    filing_dates.extend(
        item[2]
        for item in (gross_profit, operating_income, net_income, operating_cash_flow)
        if item
    )
    return QualitySnapshot(
        symbol=symbol.upper(),
        as_of=as_of,
        latest_filing_date=max(filing_dates),
        gross_profit_to_assets=ratio(gross_profit),
        operating_profitability=ratio(operating_income),
        return_on_assets=ratio(net_income),
        asset_growth=growth,
        cash_flow_to_assets=ratio(operating_cash_flow),
    )


def build_quality_history(symbol: str, companyfacts: Mapping[str, Any]) -> list[QualitySnapshot]:
    """Build one immutable feature row per SEC filing date for historical replay."""
    gaap = (companyfacts.get("facts") or {}).get("us-gaap") or {}
    filing_dates: set[date] = set()
    for tag in (
        "Assets",
        "GrossProfit",
        "OperatingIncomeLoss",
        "NetIncomeLoss",
        "NetCashProvidedByUsedInOperatingActivities",
    ):
        node = gaap.get(tag)
        if not isinstance(node, Mapping):
            continue
        for rows in (node.get("units") or {}).values():
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, Mapping) or not isinstance(row.get("filed"), str):
                    continue
                try:
                    filing_dates.add(date.fromisoformat(row["filed"]))
                except ValueError:
                    continue
    snapshots: list[QualitySnapshot] = []
    for filed in sorted(filing_dates):
        try:
            snapshots.append(build_quality_snapshot(symbol, companyfacts, as_of=filed))
        except ValueError:
            continue
    return snapshots
