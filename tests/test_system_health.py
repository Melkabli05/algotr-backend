from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.core.tables import node_status
from app.system_health import latency, next_month, order_path, percentile


def test_percentiles_and_the_slowest_routes() -> None:
    rows = [(0.0, "/a", float(ms), 200) for ms in range(1, 101)] + [(0.0, "/b", 900.0, 502)]
    found = latency(rows)
    assert found.p50 == pytest.approx(51)
    assert found.errors == 1
    assert found.slowest[0] == ("/b", 900.0)
    assert percentile([], 0.5) is None


def test_a_model_retrains_the_month_after_it_was_trained() -> None:
    assert next_month(date(2026, 11, 4)) == date(2026, 12, 1)
    assert next_month(date(2026, 12, 31)) == date(2027, 1, 1)


def test_the_order_path_times_each_stage() -> None:
    start = datetime(2026, 11, 5, 15, tzinfo=UTC)
    orders = [
        SimpleNamespace(
            created_at=start,
            submitted_at=start + timedelta(milliseconds=40),
            filled_at=start + timedelta(seconds=2),
        )
    ]
    entries = [
        SimpleNamespace(
            kind="order",
            payload={"action": "submit", "outcome": "accepted", "result": {"ms": 120.0}},
        ),
        SimpleNamespace(
            kind="order", payload={"action": "submit", "outcome": "refused", "result": None}
        ),
    ]
    stages, outcomes = order_path(orders, entries)
    assert [item.median for item in stages] == pytest.approx([120.0, 40.0, 1.96])
    assert outcomes == {"accepted": 1, "refused": 1}


def test_node_health_reports_missing_running_and_stale_heartbeats(
    client: TestClient, database: sa.engine.Engine, node_running: None
) -> None:
    response = client.get("/system/node")
    assert response.status_code == 200
    assert response.json()["up"] is True
    assert response.json()["state"] == "running"
    assert response.json()["mode"] == "paper"

    with database.begin() as connection:
        connection.execute(
            sa.update(node_status)
            .where(node_status.c.name == "heartbeat")
            .values(updated=datetime.now(UTC) - timedelta(seconds=30))
        )
    stale = client.get("/system/node").json()
    assert stale["up"] is False
    assert stale["state"] == "silent"

    with database.begin() as connection:
        connection.execute(sa.delete(node_status))
    missing = client.get("/system/node").json()
    assert missing["up"] is False
    assert missing["heartbeat"] is None
    assert missing["state"] == "never started"

    with database.begin() as connection:
        connection.execute(
            sa.insert(node_status).values(name="heartbeat", value={"open_orders": 0, "waiting": 0})
        )
    assert client.get("/system/node").json()["up"] is False
