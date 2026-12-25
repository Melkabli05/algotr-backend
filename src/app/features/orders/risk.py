import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import CryptoLatestTradeRequest, StockLatestTradeRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest
from pydantic import BaseModel
from requests import RequestException

from app.bridge.commands import Command
from app.core.book import BookGuard
from app.features.orders.schemas import Order, OrderRequest

logger = logging.getLogger(__name__)
OPEN_ORDER_LIMIT = 500
TOLERANCE = 0.01


class RiskRefusedError(ValueError):
    """Raised when an order breaks a rule of this account rather than one of Alpaca's."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class Funds(BaseModel):
    cash: float
    non_marginable_buying_power: float | None = None

    @property
    def spendable(self) -> float:
        """Never spend more than settled/non-marginable buying power when reported."""
        if self.non_marginable_buying_power is not None:
            return min(self.cash, self.non_marginable_buying_power)
        return self.cash


def entry_price(order: OrderRequest) -> float | None:
    """The price per unit an order names, if it does: a market or trailing order names none."""
    return order.limit_price or order.stop_price


def last_price(
    stocks: StockHistoricalDataClient,
    crypto: CryptoHistoricalDataClient,
    symbol: str,
    feed: DataFeed,
) -> float | None:
    try:
        if "/" in symbol:
            found = crypto.get_crypto_latest_trade(
                CryptoLatestTradeRequest(symbol_or_symbols=symbol)
            )
        else:
            found = stocks.get_stock_latest_trade(
                StockLatestTradeRequest(symbol_or_symbols=symbol, feed=feed)
            )
        return float(cast(dict[str, Any], found)[symbol]["p"])
    except (APIError, RequestException, KeyError, TypeError, ValueError) as exc:
        logger.warning("The last price of %s could not be read: %s", symbol, exc)
        return None


@dataclass
class TradeSnapshot:
    """Request-scoped cache of broker reads so one order check never repeats the same call."""

    trading: TradingClient
    stocks: StockHistoricalDataClient
    crypto: CryptoHistoricalDataClient
    feed: DataFeed
    _account: dict[str, Any] | None = field(default=None, init=False)
    _positions: list[dict[str, Any]] | None = field(default=None, init=False)
    _open_positions: dict[str, float] = field(default_factory=dict, init=False)
    _open_orders: list[Any] | None = field(default=None, init=False)
    _prices: dict[str, float | None] = field(default_factory=dict, init=False)

    def account(self) -> dict[str, Any]:
        if self._account is None:
            self._account = cast(dict[str, Any], self.trading.get_account())
        return self._account

    def positions(self) -> list[dict[str, Any]]:
        if self._positions is None:
            self._positions = cast(list[dict[str, Any]], self.trading.get_all_positions())
        return self._positions

    def open_position_value(self, symbol: str) -> float:
        key = symbol.replace("/", "")
        if key in self._open_positions:
            return self._open_positions[key]
        if self._positions is not None:
            for item in self._positions:
                if str(item.get("symbol", "")).replace("/", "") == key:
                    value = float(item["market_value"])
                    self._open_positions[key] = value
                    return value
            self._open_positions[key] = 0.0
            return 0.0
        try:
            found = cast(dict[str, Any], self.trading.get_open_position(key))
            value = float(found["market_value"])
        except APIError as exc:
            if exc.status_code == 404:
                value = 0.0
            else:
                raise
        self._open_positions[key] = value
        return value

    def open_orders(self) -> list[Any]:
        if self._open_orders is None:
            request = GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=OPEN_ORDER_LIMIT)
            self._open_orders = list(self.trading.get_orders(request))
        return self._open_orders

    def price(self, symbol: str) -> float | None:
        if symbol not in self._prices:
            self._prices[symbol] = last_price(self.stocks, self.crypto, symbol, self.feed)
        return self._prices[symbol]


def _resolve_price(
    symbol: str,
    explicit: float | None,
    *,
    snapshot: TradeSnapshot | None = None,
    stocks: StockHistoricalDataClient | None = None,
    crypto: CryptoHistoricalDataClient | None = None,
    feed: DataFeed | None = None,
) -> float | None:
    if explicit is not None:
        return explicit
    if snapshot is not None:
        return snapshot.price(symbol)
    if stocks is not None and crypto is not None and feed is not None:
        return last_price(stocks, crypto, symbol, feed)
    return None


def pending_buy_cost(
    command: Command,
    *,
    snapshot: TradeSnapshot | None = None,
    stocks: StockHistoricalDataClient | None = None,
    crypto: CryptoHistoricalDataClient | None = None,
    feed: DataFeed | None = None,
) -> float:
    """Estimated dollar cost of a queued buy command not yet settled on Alpaca."""
    payload = command.payload
    qty = float(payload.get("qty") or 0.0)
    if qty <= 0:
        return 0.0
    explicit = payload.get("limit_price") or payload.get("stop_price")
    price = _resolve_price(
        str(payload["symbol"]),
        None if explicit is None else float(explicit),
        snapshot=snapshot,
        stocks=stocks,
        crypto=crypto,
        feed=feed,
    )
    return 0.0 if price is None else qty * price


def reserved(
    trading: TradingClient,
    *,
    stocks: StockHistoricalDataClient | None = None,
    crypto: CryptoHistoricalDataClient | None = None,
    feed: DataFeed | None = None,
    snapshot: TradeSnapshot | None = None,
    pending_buys: Sequence[Command] = (),
) -> float:
    """Cash committed by open Alpaca buy orders (including market buys) and queued buy commands."""
    raw_orders = (
        snapshot.open_orders()
        if snapshot is not None
        else trading.get_orders(
            GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=OPEN_ORDER_LIMIT)
        )
    )
    total = 0.0
    seen_client_ids: set[str] = set()
    for raw in raw_orders:
        item = Order.model_validate(raw)
        if item.client_order_id:
            seen_client_ids.add(item.client_order_id)
        if item.side != "buy" or not item.qty:
            continue
        remaining = max(item.qty - item.filled_qty, 0.0)
        if remaining <= 0:
            continue
        price = _resolve_price(
            item.symbol,
            item.limit_price or item.stop_price,
            snapshot=snapshot,
            stocks=stocks,
            crypto=crypto,
            feed=feed,
        )
        if price:
            total += remaining * price
    for command in pending_buys:
        if command.client_order_id and command.client_order_id in seen_client_ids:
            continue
        total += pending_buy_cost(
            command, snapshot=snapshot, stocks=stocks, crypto=crypto, feed=feed
        )
    return total


def check_cash(
    trading: TradingClient,
    stocks: StockHistoricalDataClient,
    crypto: CryptoHistoricalDataClient,
    *,
    feed: DataFeed,
    symbol: str,
    side: str,
    qty: float,
    price: float | None,
    snapshot: TradeSnapshot | None = None,
    pending_buys: Sequence[Command] = (),
) -> None:
    """Refuse a buy that costs more than the cash left after the open buy orders: no margin.

    A buy whose cost cannot be priced is refused too, since it could not be shown to fit.
    """
    if side != "buy":
        return
    unit = _resolve_price(symbol, price, snapshot=snapshot, stocks=stocks, crypto=crypto, feed=feed)
    if unit is None:
        raise RiskRefusedError(
            f"The price of {symbol} could not be read, so this buy cannot be checked against "
            "the cash; give it a limit price or try again",
            code="NO_QUOTE",
        )
    cost = qty * unit
    raw_account = snapshot.account() if snapshot is not None else trading.get_account()
    held_cash = reserved(
        trading,
        stocks=stocks,
        crypto=crypto,
        feed=feed,
        snapshot=snapshot,
        pending_buys=pending_buys,
    )
    left = Funds.model_validate(raw_account).spendable - held_cash
    if cost > left + TOLERANCE:
        raise RiskRefusedError(
            f"A buy costing ${cost:,.2f} is more than the ${max(left, 0):,.2f} of cash "
            "left after open buy orders; this account does not borrow",
            code="CASH_INSUFFICIENT",
        )


def check_book(guard: BookGuard, order: OrderRequest) -> None:
    """Refuse a market order on a coin that its order book says would cost too much."""
    if order.type != "market" or "/" not in order.symbol:
        return
    reason = guard.refusal(order.symbol, order.side, order.qty)
    if reason is not None:
        raise RiskRefusedError(reason, code="BOOK_IMBALANCE")
