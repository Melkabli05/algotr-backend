"""Uses the real migrated test database and fixture-only disclosure rows."""

from datetime import UTC, date, datetime

import pandas as pd
import pytest
import sqlalchemy as sa

from app.core.tables import research_data
from app.features.systematic.research_export import export_quality


def test_export_quality_respects_observation_and_ingestion(database: sa.Engine) -> None:
    mapping = pd.DataFrame({"symbol": ["ABC"], "security_id": ["stable-1"]})
    payload = {
        "symbol": "ABC",
        "as_of": "2024-03-01",
        "latest_filing_date": "2024-02-29",
        "gross_profit_to_assets": 0.1,
        "operating_profitability": None,
        "return_on_assets": 0.08,
        "asset_growth": None,
        "cash_flow_to_assets": None,
    }
    with database.begin() as connection:
        with pytest.raises(ValueError, match="Blocked by data"):
            export_quality(connection, mapping, availability="filing")
        connection.execute(
            sa.insert(research_data).values(
                symbol="ABC",
                dataset="quality_snapshot",
                source="sec_edgar",
                source_key="2024-03-01",
                observation_date=date(2024, 3, 1),
                available_at=datetime(2024, 2, 29, 23, 59, tzinfo=UTC),
                recorded_at=datetime(2025, 1, 1, tzinfo=UTC),
                payload=payload,
            )
        )
        filing = export_quality(connection, mapping, availability="filing")
        ingested = export_quality(connection, mapping, availability="ingested")
        assert filing.iloc[0]["security_id"] == "stable-1"
        assert filing.iloc[0]["available_at"] == datetime.combine(
            date(2024, 3, 1), datetime.max.time(), tzinfo=UTC
        )
        assert ingested.iloc[0]["available_at"] == datetime(2025, 1, 1, tzinfo=UTC)
        assert filing.iloc[0]["feature_fund_return_on_assets"] == pytest.approx(0.08)
        assert pd.isna(filing.iloc[0]["feature_fund_asset_growth"])
        with pytest.raises(ValueError, match="one-to-one"):
            export_quality(connection, pd.concat([mapping, mapping]), availability="filing")
