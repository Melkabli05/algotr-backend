from datetime import date

import sqlalchemy as sa

from app import worker
from app.core.tables import compliance, compliance_verdicts


def _eodhd_payload(debt: float = 100.0, sector: str = "Technology") -> dict[str, object]:
    return {
        "General": {"Sector": sector, "Industry": "Software"},
        "Highlights": {"MarketCapitalization": 1000.0, "RevenueTTM": 500.0},
        "Financials": {
            "Balance_Sheet": {
                "quarterly": {
                    "2026-06-30": {
                        "shortLongTermDebtTotal": debt,
                        "cashAndShortTermInvestments": 50.0,
                        "netReceivables": 30.0,
                        "totalAssets": 800.0,
                    }
                }
            },
            "Income_Statement": {
                "quarterly": {"2026-06-30": {"totalRevenue": 500.0, "interestIncome": 5.0}}
            },
        },
    }


def test_screen_symbols_from_eodhd_writes_bitemporal_and_current_tables(
    database: sa.engine.Engine,
) -> None:
    payloads = {
        "MSFT": _eodhd_payload(debt=100.0, sector="Technology"),
        "JPM": _eodhd_payload(debt=100.0, sector="Financial Services"),
    }

    def fetch(symbol: str) -> dict[str, object]:
        if symbol == "BAD":
            raise ValueError("missing data")
        return payloads[symbol]

    with database.begin() as connection:
        count = worker.screen_symbols_from_eodhd(
            connection,
            ["MSFT", "JPM", "BTC/USD", "BAD"],
            fetch,
            as_of=date(2026, 6, 30),
        )
    assert count == 2

    with database.connect() as connection:
        current = {
            row.symbol: row.allowed
            for row in connection.execute(sa.select(compliance.c.symbol, compliance.c.allowed))
        }
        verdict_rows = connection.execute(
            sa.select(compliance_verdicts.c.symbol, compliance_verdicts.c.allowed)
        ).all()

    assert current == {"MSFT": True, "JPM": False}
    assert sorted((row.symbol, row.allowed) for row in verdict_rows) == [
        ("JPM", False),
        ("MSFT", True),
    ]
