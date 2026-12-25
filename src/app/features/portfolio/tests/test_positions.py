from collections.abc import Callable
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.bridge.commands import Command
from app.core import audit

Queued = Callable[[], list[Command]]

POSITION = {
    "symbol": "AAPL",
    "side": "long",
    "qty": "10",
    "avg_entry_price": "150.5",
    "current_price": "160",
    "market_value": "1600",
    "unrealized_pl": "95",
    "asset_id": "ignored",
}


def test_positions_are_parsed_and_trimmed(client: TestClient, trading: MagicMock) -> None:
    trading.get_all_positions.return_value = [POSITION]
    [position] = client.get("/positions").json()
    assert position["symbol"] == "AAPL"
    assert position["unrealized_pl"] == 95.0
    assert "asset_id" not in position


def test_cost_basis_and_the_day_s_profit_come_through_when_alpaca_sends_them(
    client: TestClient, trading: MagicMock
) -> None:
    full = {
        **POSITION,
        "cost_basis": "1505",
        "unrealized_plpc": "0.0631",
        "unrealized_intraday_pl": "12.5",
        "qty_available": "8",
    }
    trading.get_all_positions.return_value = [full, POSITION]
    detailed, plain = client.get("/positions").json()
    assert (detailed["cost_basis"], detailed["unrealized_plpc"]) == (1505.0, 0.0631)
    assert (detailed["unrealized_intraday_pl"], detailed["qty_available"]) == (12.5, 8.0)
    assert plain["cost_basis"] is None and plain["unrealized_intraday_pl"] is None


def test_no_positions(client: TestClient, trading: MagicMock) -> None:
    trading.get_all_positions.return_value = []
    assert client.get("/positions").json() == []


def test_close_position_queues_a_command_and_audits(
    client: TestClient, trading: MagicMock, queued: Queued
) -> None:
    assert client.delete("/positions/AAPL").status_code == 204
    trading.close_position.assert_not_called()
    [command] = queued()
    assert (command.kind, command.payload, command.source) == (
        "close_position",
        {"symbol": "AAPL"},
        "manual",
    )
    entry = audit.AuditLog(audit.AUDIT_PATH).entries()[-1].payload
    assert (entry["action"], entry["outcome"], entry["request"]) == (
        "close-position",
        "accepted",
        {"symbol": "AAPL"},
    )


def test_close_position_with_slash_in_symbol(client: TestClient, queued: Queued) -> None:
    assert client.delete("/positions/BTC/USD").status_code == 204
    [command] = queued()
    assert (command.kind, command.payload) == ("close_position", {"symbol": "BTC/USD"})


def test_close_position_normalizes_the_symbol(client: TestClient, queued: Queued) -> None:
    assert client.delete("/positions/btcusd").status_code == 204
    [command] = queued()
    assert (command.kind, command.payload) == ("close_position", {"symbol": "BTCUSD"})


@pytest.mark.parametrize("path", ["%2E%2E/orders", "..%2Forders", "AAPL%2F..%2Forders", "A%20B"])
def test_close_position_rejects_paths_that_could_reach_other_endpoints(
    client: TestClient, queued: Queued, path: str
) -> None:
    assert client.delete(f"/positions/{path}").status_code == 422
    assert queued() == []
