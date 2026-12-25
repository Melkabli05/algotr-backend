"""Autonomous node-side daily-loss and trailing-drawdown circuit breaker guard."""

import math
from dataclasses import dataclass
from datetime import date, datetime

from sqlalchemy.engine import Engine

from app.core import breakers


@dataclass(frozen=True)
class GuardThresholds:
    """Risk limits evaluated directly inside the trading node."""

    daily_loss_limit: float = 0.03
    max_drawdown: float = 0.10
    max_uncertainty: float = 0.85
    max_slippage_bps: float = 100.0
    max_stale_seconds: float = 300.0


class NodeBreakerGuard:
    """Evaluates equity, feed freshness, slippage, and uncertainty without FastAPI."""

    def __init__(self, engine: Engine, thresholds: GuardThresholds | None = None) -> None:
        self.engine = engine
        self.thresholds = thresholds or GuardThresholds()
        self.peak_equity: float | None = None
        self.session_date: date | None = None
        self.session_open_equity: float | None = None

    def evaluate(self, equity: float, now: datetime) -> list[str]:
        """Update equity high-water marks and trip Postgres breakers if limits are breached."""
        if equity <= 0.0:
            return []
        today = now.date()
        if self.session_date != today or self.session_open_equity is None:
            self.session_date = today
            self.session_open_equity = equity
        if self.peak_equity is None or equity > self.peak_equity:
            self.peak_equity = equity

        daily_loss = (self.session_open_equity - equity) / self.session_open_equity
        drawdown = (self.peak_equity - equity) / self.peak_equity
        tripped: list[str] = []

        with self.engine.begin() as connection:
            if daily_loss >= self.thresholds.daily_loss_limit:
                reason = (
                    f"Node daily loss {daily_loss:.2%} reached limit "
                    f"{self.thresholds.daily_loss_limit:.2%}"
                )
                breakers.trip(connection, breakers.SYSTEM, "system", reason, now, actor="auto")
                tripped.append(reason)
            if drawdown >= self.thresholds.max_drawdown:
                reason = (
                    f"Node trailing drawdown {drawdown:.2%} reached limit "
                    f"{self.thresholds.max_drawdown:.2%}"
                )
                breakers.trip(
                    connection, breakers.PORTFOLIO, "portfolio", reason, now, actor="auto"
                )
                tripped.append(reason)
        return tripped

    def check_uncertainty(self, uncertainty: float) -> tuple[bool, str | None]:
        """Veto a decision when model/regime uncertainty exceeds `max_uncertainty`."""
        if not math.isfinite(uncertainty):
            return False, "Non-finite uncertainty estimate"
        if uncertainty >= self.thresholds.max_uncertainty:
            return (
                False,
                f"Uncertainty {uncertainty:.2f} reached ceiling "
                f"{self.thresholds.max_uncertainty:.2f}",
            )
        return True, None

    def check_stale_feed(self, last_feed_at: datetime, now: datetime) -> list[str]:
        """Trip the system breaker if market data age exceeds `max_stale_seconds`."""
        age_seconds = (now - last_feed_at).total_seconds()
        if age_seconds <= self.thresholds.max_stale_seconds:
            return []
        reason = (
            f"Market data stale for {age_seconds:.1f}s "
            f"(limit {self.thresholds.max_stale_seconds:.1f}s)"
        )
        with self.engine.begin() as connection:
            breakers.trip(connection, breakers.SYSTEM, "system", reason, now, actor="auto")
        return [reason]

    def check_execution_slippage(
        self,
        expected_price: float,
        fill_price: float,
        side: str,
        now: datetime,
    ) -> list[str]:
        """Trip the system breaker on abnormal adverse fill slippage in basis points."""
        if (
            expected_price <= 0.0
            or not math.isfinite(expected_price)
            or not math.isfinite(fill_price)
        ):
            return []
        direction = side.strip().lower()
        if direction == "buy":
            adverse_bps = (fill_price - expected_price) / expected_price * 10_000.0
        elif direction == "sell":
            adverse_bps = (expected_price - fill_price) / expected_price * 10_000.0
        else:
            return []
        if adverse_bps < self.thresholds.max_slippage_bps:
            return []
        reason = (
            f"Abnormal execution slippage {adverse_bps:.1f} bps on {direction} "
            f"(limit {self.thresholds.max_slippage_bps:.1f} bps)"
        )
        with self.engine.begin() as connection:
            breakers.trip(connection, breakers.SYSTEM, "system", reason, now, actor="auto")
        return [reason]
