"""Counterfactual Decision Analysis evaluating executed, held-off, and rejected decisions."""

from datetime import date
from uuid import UUID

import pandas as pd
import sqlalchemy as sa
from pydantic import BaseModel
from sqlalchemy.engine import Connection

from app.core.tables import decisions


class CounterfactualOutcome(BaseModel, frozen=True):
    """Retrospective evaluation of one persisted `TradeDecision` over a forward horizon."""

    decision_id: UUID
    instrument: str
    strategy: str
    as_of: date
    action: str
    proposed_weight: float
    horizon_days: int
    realized_asset_return: float | None
    actual_pnl_contribution: float | None
    no_trade_pnl_contribution: float
    half_size_pnl_contribution: float | None
    delayed_pnl_contribution: float | None
    regret_vs_no_trade: float | None
    verdict: str


def _forward_return(
    series: pd.Series, start: date, horizon_days: int, delay_days: int = 0
) -> float | None:
    clean = series.dropna().astype(float)
    if clean.empty:
        return None
    idx = pd.DatetimeIndex(clean.index).tz_localize(None).normalize()
    pos = int(idx.searchsorted(pd.Timestamp(start).normalize(), side="left")) + delay_days
    end_pos = pos + horizon_days
    if pos < 0 or end_pos >= len(clean):
        return None
    entry_px = float(clean.iloc[pos])
    exit_px = float(clean.iloc[end_pos])
    if entry_px <= 0.0:
        return None
    return float((exit_px / entry_px) - 1.0)


def analyze_counterfactuals(
    connection: Connection,
    closes: pd.DataFrame,
    *,
    horizon_days: int = 5,
    delay_days: int = 1,
    limit: int = 50,
) -> list[CounterfactualOutcome]:
    """Compare persisted decisions against no-trade, half-size, and delayed alternatives."""
    upper = closes.copy()
    upper.columns = pd.Index([str(c).upper() for c in upper.columns])

    rows = (
        connection.execute(
            sa.select(
                decisions.c.id,
                decisions.c.instrument,
                decisions.c.strategy,
                decisions.c.as_of,
                decisions.c.action,
                decisions.c.authorized,
                decisions.c.proposed_weight,
            )
            .order_by(decisions.c.created.desc(), decisions.c.id.desc())
            .limit(limit)
        )
        .mappings()
        .all()
    )

    results: list[CounterfactualOutcome] = []
    for row in rows:
        sym = str(row["instrument"]).upper()
        as_of = row["as_of"]
        action = str(row["action"])
        weight = float(row["proposed_weight"])
        actual_w = weight if bool(row["authorized"]) else 0.0

        if sym not in upper.columns:
            results.append(
                CounterfactualOutcome(
                    decision_id=row["id"],
                    instrument=sym,
                    strategy=str(row["strategy"]),
                    as_of=as_of,
                    action=action,
                    proposed_weight=weight,
                    horizon_days=horizon_days,
                    realized_asset_return=None,
                    actual_pnl_contribution=None,
                    no_trade_pnl_contribution=0.0,
                    half_size_pnl_contribution=None,
                    delayed_pnl_contribution=None,
                    regret_vs_no_trade=None,
                    verdict="insufficient_price_data",
                )
            )
            continue

        asset_ret = _forward_return(upper[sym], as_of, horizon_days, delay_days=0)
        delayed_ret = _forward_return(upper[sym], as_of, horizon_days, delay_days=delay_days)
        if asset_ret is None:
            results.append(
                CounterfactualOutcome(
                    decision_id=row["id"],
                    instrument=sym,
                    strategy=str(row["strategy"]),
                    as_of=as_of,
                    action=action,
                    proposed_weight=weight,
                    horizon_days=horizon_days,
                    realized_asset_return=None,
                    actual_pnl_contribution=None,
                    no_trade_pnl_contribution=0.0,
                    half_size_pnl_contribution=None,
                    delayed_pnl_contribution=None,
                    regret_vs_no_trade=None,
                    verdict="pending_horizon",
                )
            )
            continue

        actual_pnl = actual_w * asset_ret
        half_pnl = 0.5 * weight * asset_ret
        delayed_pnl = (actual_w * delayed_ret) if delayed_ret is not None else None
        # Positive regret means the opposite choice (trade vs skip) would have earned more.
        alt_pnl = (weight * asset_ret) if not bool(row["authorized"]) else 0.0
        regret = float(alt_pnl - actual_pnl)

        if bool(row["authorized"]):
            verdict = "helped" if actual_pnl > 0.0 else ("hurt" if actual_pnl < 0.0 else "flat")
        else:
            verdict = (
                "saved_loss" if asset_ret < 0.0 else ("missed_gain" if asset_ret > 0.0 else "flat")
            )

        results.append(
            CounterfactualOutcome(
                decision_id=row["id"],
                instrument=sym,
                strategy=str(row["strategy"]),
                as_of=as_of,
                action=action,
                proposed_weight=weight,
                horizon_days=horizon_days,
                realized_asset_return=asset_ret,
                actual_pnl_contribution=actual_pnl,
                no_trade_pnl_contribution=0.0,
                half_size_pnl_contribution=half_pnl,
                delayed_pnl_contribution=delayed_pnl,
                regret_vs_no_trade=regret,
                verdict=verdict,
            )
        )
    return results
