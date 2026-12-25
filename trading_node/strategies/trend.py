from collections import deque
from decimal import ROUND_DOWN, Decimal
from typing import Any, Self

from nautilus_trader.model import Bar, BarType, InstrumentId, OrderSide, TimeInForce
from nautilus_trader.trading import Strategy, StrategyConfig

from trading_node.alpaca_adapter.parsing import USD


class TrendRule(Strategy):
    """The 200-day trend rule as events: each close, hold every asset above its average.

    The rule decides after every asset bar arrives. Buys have a cash-budgeted price cap;
    this bar-based diagnostic is not an exact next-open execution replay.
    The capital is split equally; each asset buys units within its share,
    and a change smaller than `band` of that share is left alone, as the autopilot's is.
    """

    def __new__(cls, *_args: Any, **_kwargs: Any) -> Self:
        return super().__new__(cls)

    def __init__(
        self,
        bar_types: list[BarType],
        window: int,
        steps: dict[InstrumentId, Decimal],
        band: float = 0.05,
        fee_rate: Decimal = Decimal("0.0005"),
    ) -> None:
        super().__init__(StrategyConfig(order_id_tag="003"))
        self.bar_types = bar_types
        self.window = window
        self.steps = steps
        self.band = band
        self.fee_rate = fee_rate
        self.closes: dict[InstrumentId, deque[float]] = {
            bar_type.instrument_id: deque(maxlen=window) for bar_type in bar_types
        }
        self.day: dict[InstrumentId, int] = {}
        self.equity: list[tuple[int, float]] = []
        self.orders = 0

    def on_start(self) -> None:
        for bar_type in self.bar_types:
            self.subscribe_bars(bar_type)

    def on_bar(self, bar: Bar) -> None:
        instrument_id = bar.bar_type.instrument_id
        self.closes[instrument_id].append(float(bar.close))
        self.day[instrument_id] = bar.ts_event
        if len(set(self.day.values())) != 1 or len(self.day) != len(self.bar_types):
            return
        self.equity.append((bar.ts_event, self.value()))
        self.rebalance()

    def value(self) -> float:
        """The account's balance plus what its open positions have gained, in dollars."""
        found = self.portfolio.equity(self.bar_types[0].instrument_id.venue)
        money = found.get(USD) if isinstance(found, dict) else found
        return float(money) if money is not None else 0.0

    def rebalance(self) -> None:
        if any(len(closes) < self.window for closes in self.closes.values()):
            return
        capital = self.value()
        share = capital / len(self.closes)
        account = self.portfolio.account(self.bar_types[0].instrument_id.venue)
        free = account.balance_free(USD) if account is not None else None
        budget = Decimal(str(float(free))) if free is not None else Decimal(0)
        for instrument_id, closes in self.closes.items():
            above = closes[-1] > sum(closes) / len(closes)
            wanted = Decimal(str(share / closes[-1])) if above else Decimal(0)
            step = self.steps[instrument_id]
            wanted = (wanted / step).to_integral_value(ROUND_DOWN) * step
            held = Decimal(str(self.portfolio.net_position(instrument_id)))
            change = wanted - held
            small = float(abs(change)) * closes[-1] < self.band * share and wanted > 0
            if abs(change) < step or small:
                continue
            instrument = self.cache.instrument(instrument_id)
            assert instrument is not None
            if change > 0:
                price = instrument.make_price(closes[-1])
                # Reserve worst-case limit notional and fee; never reuse same-cycle sells.
                unit_cost = Decimal(str(float(price))) * (Decimal(1) + self.fee_rate)
                affordable = (budget / unit_cost / step).to_integral_value(ROUND_DOWN) * step
                change = min(change, affordable)
                if change < step:
                    continue
                budget -= change * unit_cost
                order = self.order_factory.limit(
                    instrument_id,
                    OrderSide.BUY,
                    instrument.make_qty(float(change)),
                    price,
                    time_in_force=TimeInForce.IOC,
                )
            else:
                quantity = min(-change, max(held, Decimal(0)))
                if quantity < step:
                    continue
                order = self.order_factory.market(
                    instrument_id,
                    OrderSide.SELL,
                    instrument.make_qty(float(quantity)),
                    time_in_force=TimeInForce.IOC,
                )
            self.submit_order(order)
            self.orders += 1
