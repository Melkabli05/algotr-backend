"""Deterministic Market Replay producing bit-reproducible decision and execution manifests."""

import hashlib
import json
from typing import Any

import pandas as pd
from pydantic import BaseModel

from app.core import audit
from app.features.systematic import signals
from app.features.systematic.schemas import StrategySpec


class ReplayManifest(BaseModel, frozen=True):
    """Canonical hashable record proving reproducible strategy replay over historical data."""

    strategy_name: str
    spec_hash: str
    data_fingerprint: dict[str, Any]
    manifest_sha256: str
    sessions: int
    initial_equity: float
    final_equity: float
    total_orders: int
    sample_orders: list[dict[str, Any]]


def deterministic_replay(
    spec: StrategySpec,
    closes: pd.DataFrame,
    *,
    opens: pd.DataFrame | None = None,
    initial_equity: float = 100_000.0,
) -> ReplayManifest:
    """Replay `spec` causally over `closes` and emit a deterministic SHA-256 manifest."""
    if closes.empty:
        raise ValueError("closes must not be empty")
    if initial_equity <= 0.0:
        raise ValueError("initial_equity must be > 0")

    ordered_closes = closes.sort_index().reindex(sorted(closes.columns), axis=1).astype(float)
    weights = signals.weights(ordered_closes, spec).fillna(0.0)
    warmup = signals.warmup_days(spec)
    active_closes = ordered_closes.iloc[warmup:]
    active_weights = weights.iloc[warmup:]

    exec_prices = (
        opens.sort_index()
        .reindex(index=active_closes.index, columns=active_closes.columns)
        .astype(float)
        if opens is not None and not opens.empty
        else active_closes
    )

    spec_payload = spec.model_dump(mode="json")
    spec_hash = audit.digest(spec_payload)
    data_fp = audit.fingerprint(ordered_closes)

    cash = float(initial_equity)
    held: dict[str, float] = {str(sym): 0.0 for sym in active_closes.columns}
    orders: list[dict[str, Any]] = []
    nav_curve: list[float] = []
    fee_rate = float(spec.fee_bps) / 10_000.0

    prev_weights = {str(sym): 0.0 for sym in active_closes.columns}
    for stamp, close_row in active_closes.iterrows():
        day_str = pd.Timestamp(stamp).date().isoformat()
        exec_row = exec_prices.loc[stamp]
        exec_px_map: dict[str, float] = {}
        for sym in active_closes.columns:
            name = str(sym)
            raw_exec = exec_row[sym]
            raw_close = close_row[sym]
            px = float(raw_exec) if pd.notna(raw_exec) else float(raw_close)
            if pd.notna(px) and px > 0.0:
                exec_px_map[name] = px

        # Mark pre-trade equity strictly at execution prices (never day t close on open fills).
        equity = cash + sum(held[name] * exec_px_map[name] for name in exec_px_map)

        pending_sells: list[tuple[str, float, float]] = []
        pending_buys: list[tuple[str, float, float]] = []
        for name, px in exec_px_map.items():
            target_w = prev_weights[name]
            target_qty = (target_w * equity) / px
            delta = round(target_qty - held[name], 6)
            if abs(delta) * px >= 10.0:
                if delta < 0.0:
                    pending_sells.append((name, abs(delta), px))
                else:
                    pending_buys.append((name, delta, px))

        # Execute sells first so proceeds settle before buys.
        for name, qty, px in pending_sells:
            notional = qty * px
            fee = notional * fee_rate
            cash += notional - fee
            held[name] -= qty
            orders.append(
                {
                    "date": day_str,
                    "symbol": name,
                    "side": "sell",
                    "qty": round(qty, 6),
                    "price": round(px, 6),
                    "fee": round(fee, 6),
                }
            )

        # Execute buys clamped to available cash (strict cash-only / zero-margin invariant).
        for name, qty, px in pending_buys:
            max_notional = max(0.0, cash / (1.0 + fee_rate))
            affordable_qty = round(min(qty, max_notional / px), 6)
            notional = affordable_qty * px
            if notional < 10.0 or affordable_qty <= 0.0:
                continue
            fee = notional * fee_rate
            cash = max(0.0, cash - notional - fee)
            held[name] += affordable_qty
            orders.append(
                {
                    "date": day_str,
                    "symbol": name,
                    "side": "buy",
                    "qty": round(affordable_qty, 6),
                    "price": round(px, 6),
                    "fee": round(fee, 6),
                }
            )

        final_day_eq = cash + sum(
            held[str(sym)] * float(close_row[sym])
            for sym in active_closes.columns
            if pd.notna(close_row[sym])
        )
        nav_curve.append(round(final_day_eq, 6))
        prev_weights = {
            str(sym): float(active_weights.loc[stamp, sym]) for sym in active_closes.columns
        }

    final_equity = float(nav_curve[-1]) if nav_curve else float(initial_equity)
    canonical = json.dumps(
        {
            "spec_hash": spec_hash,
            "data_sha256": data_fp["sha256"],
            "initial_equity": round(float(initial_equity), 6),
            "final_equity": round(final_equity, 6),
            "nav_curve": nav_curve,
            "orders": orders,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()

    return ReplayManifest(
        strategy_name=spec.name,
        spec_hash=spec_hash,
        data_fingerprint=data_fp,
        manifest_sha256=digest,
        sessions=len(nav_curve),
        initial_equity=float(initial_equity),
        final_equity=final_equity,
        total_orders=len(orders),
        sample_orders=orders[:20],
    )
