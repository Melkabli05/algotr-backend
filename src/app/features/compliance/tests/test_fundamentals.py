from datetime import date
from unittest.mock import MagicMock

import pytest

from app.features.compliance import fundamentals, standards


def test_from_eodhd_extracts_ratios_and_prohibited_sectors() -> None:
    payload = {
        "General": {"Sector": "Technology", "Industry": "Consumer Electronics"},
        "Highlights": {"MarketCapitalization": 1000.0, "RevenueTTM": 500.0},
        "Financials": {
            "Balance_Sheet": {
                "quarterly": {
                    "2026-06-30": {
                        "shortLongTermDebtTotal": 150.0,
                        "cashAndShortTermInvestments": 100.0,
                        "netReceivables": 40.0,
                        "totalAssets": 800.0,
                    }
                }
            },
            "Income_Statement": {
                "quarterly": {"2026-06-30": {"totalRevenue": 500.0, "interestIncome": 5.0}}
            },
        },
    }
    snap = fundamentals.from_eodhd("AAPL", payload, as_of=date(2026, 6, 30))
    verdict = standards.evaluate(snap, "AAOIFI_21")
    assert verdict.allowed is True
    assert verdict.status == "compliant"

    bank_payload = {
        **payload,
        "General": {"Sector": "Financial Services", "Industry": "Banks"},
    }
    bank_snap = fundamentals.from_eodhd("JPM", bank_payload, as_of=date(2026, 6, 30))
    bank_verdict = standards.evaluate(bank_snap, "AAOIFI_21")
    assert bank_verdict.allowed is False
    assert bank_verdict.business_passed is False


def test_from_eodhd_refuses_missing_denominator() -> None:
    with pytest.raises(ValueError, match="missing positive denominator"):
        fundamentals.from_eodhd("BAD", {}, as_of=date(2026, 6, 30))


def test_from_edgar_companyfacts_respects_as_of_cutoff() -> None:
    companyfacts = {
        "facts": {
            "us-gaap": {
                "LongTermDebt": {
                    "units": {
                        "USD": [
                            {"end": "2025-12-31", "filed": "2026-02-01", "val": 100.0},
                            {"end": "2025-12-31", "filed": "2026-07-01", "val": 700.0},
                            {"end": "2026-09-30", "filed": "2026-10-30", "val": 900.0},
                        ]
                    }
                },
                "Revenues": {
                    "units": {"USD": [{"end": "2025-12-31", "filed": "2026-02-01", "val": 1000.0}]}
                },
                "Assets": {
                    "units": {"USD": [{"end": "2025-12-31", "filed": "2026-02-01", "val": 1000.0}]}
                },
            }
        }
    }
    snap = fundamentals.from_edgar_companyfacts(
        "MSFT",
        companyfacts,
        market_cap=1000.0,
        as_of=date(2026, 6, 30),
    )
    assert snap.interest_bearing_debt == 100.0
    assert standards.evaluate(snap, "AAOIFI_21").allowed is True


def test_screen_and_record_persists_verdict_row() -> None:
    conn = MagicMock()
    conn.execute.return_value.scalar_one.return_value = 42
    snap = fundamentals.from_edgar_companyfacts(
        "MSFT",
        {"facts": {"us-gaap": {}}},
        market_cap=1000.0,
        as_of=date(2026, 6, 30),
    )
    verdict, row_id = fundamentals.screen_and_record(conn, snap, source="edgar")
    assert verdict.allowed is True
    assert row_id == 42
    assert conn.execute.called
