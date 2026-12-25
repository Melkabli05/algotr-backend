"""Read-only export of stored SEC quality vintages into the research panel contract."""

from datetime import UTC, datetime
from typing import Literal

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.engine import Connection

from app.core.tables import research_data
from app.features.systematic.fundamental_data import QualitySnapshot

Availability = Literal["filing", "ingested"]
FEATURES = (
    "gross_profit_to_assets",
    "operating_profitability",
    "return_on_assets",
    "asset_growth",
    "cash_flow_to_assets",
)


def export_quality(
    connection: Connection, mapping: pd.DataFrame, *, availability: Availability
) -> pd.DataFrame:
    """Require an externally verified one-to-one ticker/security-ID mapping.

    Filing mode reconstructs disclosure availability; ingested mode also respects actual
    database ingestion time. Neither treats today's symbol list as historical membership.
    """
    if availability not in ("filing", "ingested"):
        raise ValueError("Unsupported availability mode")
    if (
        mapping[["symbol", "security_id"]].isna().any().any()
        or mapping["symbol"].duplicated().any()
        or mapping["security_id"].duplicated().any()
        or mapping.empty
    ):
        raise ValueError("Verified one-to-one historical security mapping required")
    ids = dict(zip(mapping["symbol"], mapping["security_id"], strict=True))
    if any(not isinstance(x, str) or not x.strip() for x in (*ids.keys(), *ids.values())):
        raise ValueError("Missing symbol/security ID")
    stmt = (
        sa.select(research_data)
        .where(
            research_data.c.dataset == "quality_snapshot",
            research_data.c.source == "sec_edgar",
            research_data.c.symbol.in_(list(ids)),
        )
        .order_by(research_data.c.observation_date, research_data.c.id)
    )
    rows: list[dict[str, object]] = []
    for result in connection.execute(stmt).mappings():
        snapshot = QualitySnapshot.model_validate(result["payload"])
        if snapshot.symbol != result["symbol"] or snapshot.as_of != result["observation_date"]:
            raise ValueError("Stored quality snapshot identity mismatch")
        # Old snapshots may have latest_filing_date earlier than their observation date.
        # Never expose a snapshot before both dates have passed.
        known = max(
            result["available_at"],
            datetime.combine(snapshot.as_of, datetime.max.time(), tzinfo=UTC),
            datetime.combine(snapshot.latest_filing_date, datetime.max.time(), tzinfo=UTC),
        )
        if availability == "ingested":
            known = max(known, result["recorded_at"])
        rows.append(
            {
                "security_id": ids[snapshot.symbol],
                "available_at": known,
                "observation_date": snapshot.as_of,
                "source_key": result["source_key"],
                "recorded_at": result["recorded_at"],
                "availability_mode": availability,
                **{f"feature_fund_{name}": getattr(snapshot, name) for name in FEATURES},
            }
        )
    if not rows:
        raise ValueError("Blocked by data: no mapped SEC quality snapshots")
    frame = pd.DataFrame(rows)
    frame["observation_date"] = pd.to_datetime(frame["observation_date"], utc=True)
    # Multiple snapshots may have arrived in the same ingestion batch. Keep the most
    # recent observation available at that timestamp, not an arbitrary database row.
    ordered = (
        frame.sort_values(["security_id", "available_at", "observation_date", "source_key"])
        .drop_duplicates(["security_id", "available_at"], keep="last")
        .reset_index(drop=True)
    )
    latest = ordered.groupby("security_id")["observation_date"].cummax()
    return ordered.loc[ordered["observation_date"] == latest].reset_index(drop=True)
