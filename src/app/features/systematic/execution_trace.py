"""Read-only evidence from persisted arbitration decisions, never timestamp guesses."""

from datetime import datetime
from typing import Any
from uuid import UUID

import sqlalchemy as sa
from pydantic import BaseModel
from sqlalchemy.engine import Connection

from app.bridge import commands, node_state
from app.core.tables import arbiter_runs, decisions, node_orders, order_commands


class ArbitrationTrace(BaseModel):
    id: int
    time: datetime
    target_batch_id: UUID | None
    equity: float
    targets: list[dict[str, Any]]
    weights: dict[str, float]
    notes: list[str]
    orders: list[dict[str, Any]]
    detail: str | None
    command_id: UUID | None
    command: commands.Command | None = None
    events: list[commands.CommandEvent] = []
    node_orders: list[node_state.NodeOrder] = []
    fills: list[node_state.NodeFill] = []


def recent(connection: Connection, limit: int, batch: UUID | None = None) -> list[ArbitrationTrace]:
    query = sa.select(arbiter_runs).order_by(arbiter_runs.c.id.desc()).limit(limit)
    if batch is not None:
        query = query.where(arbiter_runs.c.target_batch_id == batch)
    traces = []
    for row in connection.execute(query):
        trace = ArbitrationTrace.model_validate(row._mapping)
        if trace.command_id is not None:
            evidence = command_trace(connection, trace.command_id)
            trace.command = evidence.command
            trace.events = evidence.events
            trace.node_orders = evidence.node_orders
            trace.fills = evidence.fills
        traces.append(trace)
    return traces


class CommandTrace(BaseModel):
    command: commands.Command | None
    events: list[commands.CommandEvent]
    node_orders: list[node_state.NodeOrder]
    fills: list[node_state.NodeFill]


def command_trace(connection: Connection, command_id: UUID) -> CommandTrace:
    direct = sa.select(node_orders.c.client_order_id).where(node_orders.c.command_id == command_id)
    rows = connection.execute(
        sa.select(node_orders)
        .where(sa.or_(node_orders.c.command_id == command_id, node_orders.c.primary_id.in_(direct)))
        .order_by(node_orders.c.created, node_orders.c.client_order_id)
    )
    orders = [node_state.NodeOrder.model_validate(item._mapping) for item in rows]
    return CommandTrace(
        command=commands.get(connection, command_id),
        events=commands.events(connection, command_id),
        node_orders=orders,
        fills=node_state.fills(connection, [item.client_order_id for item in orders]),
    )


class DecisionExecutionTrace(BaseModel):
    decision_id: UUID
    commands: list[CommandTrace]


def decision_trace(connection: Connection, decision_id: UUID) -> DecisionExecutionTrace | None:
    if (
        connection.execute(
            sa.select(decisions.c.id).where(decisions.c.id == decision_id)
        ).scalar_one_or_none()
        is None
    ):
        return None
    ids: list[UUID] = list(
        connection.execute(
            sa.select(order_commands.c.id)
            .where(order_commands.c.decision_id == decision_id)
            .order_by(order_commands.c.created, order_commands.c.id)
        ).scalars()
    )
    return DecisionExecutionTrace(
        decision_id=decision_id, commands=[command_trace(connection, item) for item in ids]
    )
