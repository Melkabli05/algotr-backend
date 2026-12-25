"""Autonomous node-side daily-loss and trailing-drawdown circuit breaker guard."""

from dataclasses import dataclass
from datetime import date, datetime

from sqlalchemy.engine import Engine

from app.core import breakers


@dataclass(frozen=True)
class GuardThresholds:
    """Risk limits evaluated directly inside the trading node."""

    daily_loss_limit: float = 0.03
    max_drawdown: float = 0.10


class NodeBreakerGuard:
    """Evaluates equity against daily-loss and trailing-drawdown limits without FastAPI."""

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
