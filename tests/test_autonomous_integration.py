"""Regression evidence from isolated database and synthetic test fixtures only."""

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.bridge import commands
from app.core import registry, tables
from app.features.systematic import agents, model_registry, readiness
from app.features.systematic.execution_trace import recent
from app.features.systematic.nav import Book
from app.features.systematic.schemas import AutomationConfig, AutomationStatus
from app.features.systematic.schemas_models import AgentModel

NodeOrderMaker = Callable[..., dict[str, Any]]


def test_exact_batch_and_decision_execution_trace(
    client: TestClient, database: sa.Engine, node_order: NodeOrderMaker
) -> None:
    batch, unrelated, decision_id = uuid4(), uuid4(), uuid4()
    with database.begin() as conn:
        conn.execute(
            sa.insert(tables.decisions).values(
                id=decision_id,
                as_of=date(2026, 12, 25),
                instrument="SPUS",
                strategy="test",
                action="authorize",
                authorized=True,
                proposed_weight=0.1,
                payload={},
            )
        )
        linked = commands.submit(conn, "submit", {"symbol": "SPUS"}, decision_id=decision_id)
        other = commands.submit(conn, "rebalance", {}, "arbiter")
        for token, cmd in [(batch, linked), (unrelated, other)]:
            conn.execute(
                sa.insert(tables.arbiter_runs).values(
                    equity=1000,
                    targets=[],
                    weights={},
                    notes=[],
                    orders=[],
                    command_id=cmd.id,
                    target_batch_id=token,
                )
            )
    node_order(client_order_id="primary", command_id=linked.id)
    node_order(client_order_id="child", primary_id="primary")
    node_order(client_order_id="unrelated", command_id=other.id)
    with database.begin() as conn:
        conn.execute(
            sa.insert(tables.node_fills).values(
                trade_id="fill",
                client_order_id="child",
                instrument_id="SPUS.ALPACA",
                side="buy",
                quantity=1,
                price=50,
                time=datetime.now(UTC),
            )
        )
        [trace] = recent(conn, 20, batch)
        assert trace.command is not None and trace.command.id == linked.id
        assert {item.client_order_id for item in trace.node_orders} == {"primary", "child"}
        assert [item.trade_id for item in trace.fills] == ["fill"]
    result = client.get(f"/systematic/execution-trace?batch={batch}")
    assert result.status_code == 200 and len(result.json()) == 1
    response = client.get(f"/intelligence/decisions/{decision_id}/trace")
    assert response.status_code == 200
    [result] = response.json()["commands"]
    assert result["command"]["id"] == str(linked.id)
    assert [event["status"] for event in result["events"]] == ["pending"]
    assert result["fills"][0]["trade_id"] == "fill"
    assert client.get(f"/intelligence/decisions/{uuid4()}/trace").status_code == 404


def test_explicit_decision_link_does_not_replace_order_gate(
    client: TestClient, database: sa.Engine, node_running: None
) -> None:
    decision_id = uuid4()
    with database.begin() as conn:
        conn.execute(
            sa.insert(tables.decisions).values(
                id=decision_id,
                as_of=date(2026, 12, 25),
                instrument="MSFT",
                strategy="test",
                action="authorize",
                authorized=True,
                proposed_weight=0.1,
                payload={},
            )
        )
    body = {
        "symbol": "MSFT",
        "side": "buy",
        "type": "market",
        "qty": 1,
        "decision_id": str(decision_id),
    }
    assert client.post("/orders", json={**body, "symbol": "AAPL"}).status_code == 422
    assert client.post("/orders", json={**body, "decision_id": str(uuid4())}).status_code == 422
    response = client.post("/orders", json=body)
    assert response.status_code == 201
    [linked] = client.get(f"/intelligence/decisions/{decision_id}/trace").json()["commands"]
    assert linked["command"]["decision_id"] == str(decision_id)
    assert linked["command"]["status"] == "pending"


def test_registry_promotion_requires_forward_evidence_and_unchanged_artifacts(
    database: sa.Engine, tmp_path: Path
) -> None:
    reg = model_registry.AgentRegistry()
    first = date(2026, 1, 1)
    candidates = []
    for version in (1, 2):
        model = AgentModel(
            algorithm="ppo",
            version=version,
            trained=first,
            first=first,
            last=first,
            days=1,
            seed=1,
            timesteps=1,
            in_sample_sharpe=1,
        )
        artifact = tmp_path / f"v{version}.zip"
        artifact.write_text(f"test {version}")
        artifact.with_suffix(".json").write_text("{}")
        reg.publish(
            model, str(artifact), {}, [{"name": "admitted", "passed": True}], {"test": "v1"}
        )
        candidates.append(model)
    champion, challenger = candidates
    reg.promote(champion, "test", "Fixture only")
    dates = [first + timedelta(days=i) for i in range(1, 31)]
    returns = [0.002 * ((i % 5) - 1.5) for i in range(30)]
    base = agents.Shadow(assets=["SPUS"], dates=dates, returns=returns)
    candidate = agents.Shadow(assets=["SPUS"], dates=dates, returns=[v + 0.001 for v in returns])
    with pytest.raises(registry.GateError, match="Insufficient"):
        reg.promote_challenger(
            challenger,
            champion,
            candidate.model_copy(update={"dates": dates[:-1], "returns": candidate.returns[:-1]}),
            base,
            {"test": "v1"},
        )
    assert not reg.eligible("ppo", 1, {"test": "v1"})
    scaler = tmp_path / "v2.json"
    scaler.write_text("changed")
    with pytest.raises(registry.GateError, match="scaling"):
        reg.promote_challenger(challenger, champion, candidate, base, {"test": "v1"})
    assert reg.production("ppo")[0].version == 1  # type: ignore[index]
    scaler.write_text("{}")
    reg.promote_challenger(challenger, champion, candidate, base, {"test": "v1"})
    assert reg.eligible("ppo", 2, {"test": "v1"})
    assert not reg.eligible("ppo", 2, {"test": "v2"})
    with database.begin() as conn:
        found = registry.get(conn, "ppo-v2")
        assert found.deployment_stage == "production"
        assert found.metrics["promotion_evidence"]["sessions"] == 30
        assert registry.get(conn, "ppo-v1").deployment_stage == "archived"


def test_readiness_never_authorizes() -> None:
    status = AutomationStatus(
        config=AutomationConfig(mode="paper"),
        next_run=None,
        halted=None,
        book=Book(),
        books={},
        runs=[],
    )
    unknown = readiness.assess(status, None)
    assert unknown.state == "unknown" and unknown.authorization_verified is False
    blocked = readiness.assess(status, False, [readiness.check("Ledger", "blocked", "Mismatch")])
    assert blocked.state == "blocked" and blocked.authorization_verified is False
