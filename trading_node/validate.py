"""Run a trend rule through NautilusTrader's event-driven backtest and write what it did."""

import argparse
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from nautilus_trader.backtest import BacktestEngine
from nautilus_trader.common import LoggerConfig, LogLevel
from nautilus_trader.config import BacktestEngineConfig
from nautilus_trader.execution import MakerTakerFeeModel
from nautilus_trader.model import (
    AccountType,
    Bar,
    BarType,
    Currency,
    CurrencyPair,
    Equity,
    InstrumentId,
    Money,
    OmsType,
    Price,
    Quantity,
    Symbol,
    TraderId,
)

from trading_node.alpaca_adapter.constants import ALPACA_VENUE
from trading_node.alpaca_adapter.parsing import USD, instrument_id_of
from trading_node.strategies.plan import daily_bar_type
from trading_node.strategies.trend import TrendRule

CASH = 100_000.0
SESSION_END = pd.Timedelta(hours=21)
COIN_SIZE = Decimal("0.000001")
VOLUME = 10**9


def instrument_of(symbol: str) -> Equity | CurrencyPair:
    """An instrument for the backtest: whole shares for a stock, a millionth for a coin."""
    instrument_id = instrument_id_of(symbol)
    if "/" in symbol:
        base, _ = symbol.split("/")
        return CurrencyPair(
            instrument_id=instrument_id,
            raw_symbol=Symbol(symbol),
            base_currency=Currency.from_str(base),
            quote_currency=USD,
            price_precision=2,
            size_precision=6,
            price_increment=Price.from_str("0.01"),
            size_increment=Quantity.from_str(str(COIN_SIZE)),
            ts_event=0,
            ts_init=0,
        )
    return Equity(
        instrument_id=instrument_id,
        raw_symbol=Symbol(symbol),
        currency=USD,
        price_precision=4,
        price_increment=Price.from_str("0.0001"),
        lot_size=Quantity.from_int(1),
        ts_event=0,
        ts_init=0,
    )


def bars_of(
    instrument: Equity | CurrencyPair, rows: pd.DataFrame, *, legacy: bool = False
) -> list[Bar]:
    """Use recorded OHLCV and timestamps; legacy approximations are opt-in diagnostics."""
    bar_type = daily_bar_type(instrument.id)
    found = []
    for row in rows.itertuples():
        if legacy:
            stamp = (pd.Timestamp(row.date, tz="UTC") + SESSION_END).value
            available = stamp
            high, low, volume = max(row.open, row.close), min(row.open, row.close), VOLUME
        else:
            stamp = row.close_at.value
            available = row.available_at.value
            high, low, volume = row.high, row.low, row.volume
        found.append(
            Bar(
                bar_type=bar_type,
                open=instrument.make_price(row.open),
                high=instrument.make_price(high),
                low=instrument.make_price(low),
                close=instrument.make_price(row.close),
                volume=instrument.make_qty(volume),
                ts_event=stamp,
                ts_init=available,
            )
        )
    return found


def paid(commissions: object) -> float:
    """The dollars in a fills report's commission cell, a list like ['49.99 USD']."""
    items = commissions if isinstance(commissions, list) else [commissions]
    return sum(float(str(item).strip("[]'").split()[0]) for item in items if str(item).strip("[]"))


def validate_prices(prices: pd.DataFrame, *, legacy: bool) -> pd.DataFrame:
    frame = prices.copy()
    keys = ["date", "symbol"]
    columns = ["open", "close"] if legacy else ["open", "close", "high", "low", "volume"]
    required = keys + columns + ([] if legacy else ["close_at", "available_at"])
    if frame.empty or not set(required).issubset(frame.columns):
        raise ValueError("Blocked by data: recorded OHLCV and availability timestamps required")
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Missing or duplicate session/security keys")
    frame[columns] = frame[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[columns]).all().all() or (frame[["open", "close"]] <= 0).any().any():
        raise ValueError("Invalid prices")
    if not legacy:
        for col in ("close_at", "available_at"):
            if not frame[col].astype(str).str.contains(r"(?:Z|[+-]\d\d:\d\d)$").all():
                raise ValueError(f"{col} requires explicit UTC offsets")
            frame[col] = pd.to_datetime(frame[col], utc=True, format="mixed")
        if (
            (frame["available_at"] < frame["close_at"]).any()
            or (frame["high"] < frame[["open", "close"]].max(axis=1)).any()
            or (frame["low"] > frame[["open", "close"]].min(axis=1)).any()
            or (frame["low"] <= 0).any()
            or (frame["volume"] < 0).any()
        ):
            raise ValueError("Invalid OHLCV or availability")
        if not frame.groupby("date")["close_at"].nunique().eq(1).all():
            raise ValueError("This diagnostic requires a synchronized session calendar")
    return frame


def run(
    prices: pd.DataFrame, window: int, fee_bps: float, *, legacy: bool = False
) -> dict[str, Any]:
    """The rule's daily account value, its orders and its fees over `prices` (date, symbol,
    open, close)."""
    if window < 2 or not np.isfinite(fee_bps) or not 0 <= fee_bps <= 1000:
        raise ValueError("Invalid replay window or fees")
    prices = validate_prices(prices, legacy=legacy)
    engine = BacktestEngine(
        BacktestEngineConfig(
            trader_id=TraderId("VALIDATOR-001"), logging=LoggerConfig(stdout_level=LogLevel.ERROR)
        )
    )
    fee = Decimal(str(fee_bps)) / Decimal(10_000)
    engine.add_venue(
        venue=ALPACA_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(CASH, USD)],
        fee_model=MakerTakerFeeModel(maker_rate=fee, taker_rate=fee),
    )
    bar_types: list[BarType] = []
    steps: dict[InstrumentId, Decimal] = {}
    for symbol, rows in prices.groupby("symbol"):
        instrument = instrument_of(str(symbol))
        engine.add_instrument(instrument)
        engine.add_data(bars_of(instrument, rows.sort_values("date"), legacy=legacy))
        bar_types.append(daily_bar_type(instrument.id))
        steps[instrument.id] = COIN_SIZE if "/" in str(symbol) else Decimal(1)
    strategy = TrendRule(bar_types, window, steps, fee_rate=fee)
    engine.add_strategy(strategy)
    engine.run()
    fills = engine.generate_order_fills_report()
    commissions = 0.0 if fills.empty else sum(paid(item) for item in fills["commissions"])
    result = {
        "equity": [
            [pd.Timestamp(stamp, tz="UTC").strftime("%Y-%m-%d"), value]
            for stamp, value in strategy.equity
        ],
        "orders": strategy.orders,
        "fills": 0 if fills.empty else len(fills),
        "commissions": commissions,
        "execution_assumptions": (
            "legacy open/close only; assumed range and volume"
            if legacy
            else "recorded OHLCV; bar-based execution, not calibrated order-book liquidity"
        ),
        "trading_eligible": False,
    }
    engine.dispose()
    return result


def parity_summary(
    nautilus_equity: list[list[Any]],
    vectorized_returns: pd.Series,
) -> dict[str, float | None]:
    """Compare NautilusTrader event-driven equity curve returns with vectorized research returns."""
    if len(nautilus_equity) < 2:
        return {
            "days": 0.0,
            "max_daily_return_diff": None,
            "mean_abs_daily_diff": None,
            "cumulative_return_gap": None,
        }
    dates = pd.to_datetime([row[0] for row in nautilus_equity])
    values = pd.Series([float(row[1]) for row in nautilus_equity], index=dates, dtype=float)
    nautilus_rets = values.pct_change().dropna()
    vec = vectorized_returns.copy()
    idx = pd.DatetimeIndex(vec.index)
    vec.index = (idx.tz_convert(None) if idx.tz is not None else idx).normalize()
    aligned = pd.concat(
        [nautilus_rets.rename("nautilus"), vec.rename("vectorized")],
        axis=1,
        join="inner",
    ).dropna()
    if len(aligned) < 2:
        return {
            "days": float(len(aligned)),
            "max_daily_return_diff": None,
            "mean_abs_daily_diff": None,
            "cumulative_return_gap": None,
        }
    diff = (aligned["nautilus"] - aligned["vectorized"]).abs()
    cum_nautilus = float((1.0 + aligned["nautilus"]).prod() - 1.0)
    cum_vec = float((1.0 + aligned["vectorized"]).prod() - 1.0)
    return {
        "days": float(len(aligned)),
        "max_daily_return_diff": float(diff.max()),
        "mean_abs_daily_diff": float(diff.mean()),
        "cumulative_return_gap": abs(cum_nautilus - cum_vec),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prices",
        type=Path,
        required=True,
        help="CSV: date, symbol, open, high, low, close, volume, close_at, available_at",
    )
    parser.add_argument("--window", type=int, required=True)
    parser.add_argument("--fee-bps", type=float, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument(
        "--legacy-open-close",
        action="store_true",
        help="Opt-in approximate fixture diagnostic; not execution evidence",
    )
    args = parser.parse_args()
    found = run(pd.read_csv(args.prices), args.window, args.fee_bps, legacy=args.legacy_open_close)
    args.result.write_text(json.dumps(found))


if __name__ == "__main__":
    main()
