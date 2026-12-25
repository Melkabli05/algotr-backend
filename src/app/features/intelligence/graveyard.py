"""Strategy Graveyard: persistent institutional memory of failed or retired hypotheses.

Prevents repeating unsuccessful research by archiving every rejected or retired strategy's
specification, hash, hypothesis, metrics, failure reasons, and regime context in Postgres.
"""

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import sqlalchemy as sa
from pydantic import BaseModel, Field
from sqlalchemy.engine import Connection

from app.core import audit
from app.core.tables import strategy_graveyard


class GraveyardRecordRequest(BaseModel, frozen=True):
    """Payload archiving a failed or retired strategy hypothesis."""

    strategy_name: str = Field(min_length=1, max_length=64)
    hypothesis: str = Field(min_length=1, max_length=2000)
    spec: dict[str, Any]
    metrics: dict[str, Any] = Field(default_factory=dict)
    failure_reasons: list[str] = Field(min_length=1)
    regime_context: str = Field(default="unknown", max_length=32)
    retired_from: str = Field(default="research", max_length=16)


class GraveyardEntry(BaseModel, frozen=True):
    """Persisted Strategy Graveyard record."""

    id: UUID
    recorded_at: datetime
    strategy_name: str
    spec_hash: str
    hypothesis: str
    spec: dict[str, Any]
    metrics: dict[str, Any]
    failure_reasons: list[str]
    regime_context: str
    retired_from: str


def bury_strategy(connection: Connection, request: GraveyardRecordRequest) -> GraveyardEntry:
    """Persist a failed or retired strategy hypothesis and return the stored record."""
    spec_hash = audit.digest(request.spec)
    entry_id = uuid4()
    row = (
        connection.execute(
            sa.insert(strategy_graveyard)
            .values(
                id=entry_id,
                strategy_name=request.strategy_name,
                spec_hash=spec_hash,
                hypothesis=request.hypothesis,
                spec=request.spec,
                metrics=request.metrics,
                failure_reasons=request.failure_reasons,
                regime_context=request.regime_context,
                retired_from=request.retired_from,
            )
            .returning(*strategy_graveyard.c)
        )
        .mappings()
        .one()
    )
    return GraveyardEntry.model_validate(dict(row))


def list_graveyard(
    connection: Connection,
    *,
    strategy_name: str | None = None,
    limit: int = 50,
) -> list[GraveyardEntry]:
    """Retrieve archived failed/retired hypotheses, newest first."""
    stmt = (
        sa.select(strategy_graveyard)
        .order_by(strategy_graveyard.c.recorded_at.desc(), strategy_graveyard.c.id.desc())
        .limit(limit)
    )
    if strategy_name is not None:
        stmt = stmt.where(strategy_graveyard.c.strategy_name == strategy_name)
    rows = connection.execute(stmt).mappings().all()
    return [GraveyardEntry.model_validate(dict(row)) for row in rows]


def find_prior_failures(connection: Connection, spec: dict[str, Any]) -> list[GraveyardEntry]:
    """Return any graveyard entries matching the exact canonical digest of `spec`."""
    spec_hash = audit.digest(spec)
    rows = (
        connection.execute(
            sa.select(strategy_graveyard)
            .where(strategy_graveyard.c.spec_hash == spec_hash)
            .order_by(strategy_graveyard.c.recorded_at.desc())
        )
        .mappings()
        .all()
    )
    return [GraveyardEntry.model_validate(dict(row)) for row in rows]
