from datetime import UTC, date, datetime

import sqlalchemy as sa
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from app.core import data_quality
from app.core.broker import CryptoData, StockData
from app.core.data_quality import DataReliabilityReport
from app.core.database import transaction
from app.core.tables import data_quality as findings_table
from app.quant import history

router = APIRouter(prefix="/data-quality", tags=["data-quality"])


class FindingRow(BaseModel):
    id: int
    time: datetime
    source: str
    symbol: str
    session: date
    quality_flags: int
    reason_code: str
    detail: str
    digest: str


class Report(BaseModel):
    verified: bool
    findings: list[FindingRow]


@router.get("")
def read_findings(limit: int = 200) -> Report:
    """The latest data quality findings and whether their hash chain is intact."""
    with transaction() as connection:
        rows = connection.execute(
            sa.select(findings_table).order_by(findings_table.c.id.desc()).limit(limit)
        )
        found = [FindingRow.model_validate(row._mapping) for row in rows]
        return Report(verified=data_quality.verify(connection), findings=found)


@router.get("/reliability/{symbol:path}")
def read_reliability(
    stocks: StockData,
    crypto: CryptoData,
    symbol: str,
    min_score: float = Query(default=70.0, ge=0.0, le=100.0),
) -> DataReliabilityReport:
    """Compute the 0-100 Data Reliability Score and tradability flag for `symbol`."""
    name = symbol.upper()
    try:
        closes = history.cached_closes(stocks, crypto, [name])
        if name not in closes.columns:
            raise HTTPException(status_code=422, detail=f"No close series available for {name}")
        return data_quality.reliability_score(
            closes[name],
            name,
            datetime.now(UTC),
            min_score=min_score,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
