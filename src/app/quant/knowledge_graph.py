"""Financial Knowledge Graph linking strategies, assets, ETF holdings, sectors, and compliance."""

from collections import deque
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

NodeKind = Literal["strategy", "instrument", "sector", "compliance_status", "event"]
EdgeKind = Literal[
    "holds",
    "belongs_to",
    "etf_constituent",
    "correlated_with",
    "compliance_verdict",
    "affected_by",
]


class GraphNode(BaseModel, frozen=True):
    """Vertex in the Algotr financial knowledge graph."""

    id: str
    kind: NodeKind
    label: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel, frozen=True):
    """Weighted typed relationship connecting two graph nodes."""

    source: str
    target: str
    kind: EdgeKind
    weight: float = 1.0
    detail: str = ""


class ImpactExposure(BaseModel, frozen=True):
    """Propagated exposure path reached within `max_hops` from a shock/query node."""

    target_id: str
    target_kind: NodeKind
    hops: int
    path: list[str]
    propagated_weight: float


class KnowledgeGraphSnapshot(BaseModel, frozen=True):
    """Immutable snapshot of nodes and edges for relationship queries and impact analysis."""

    nodes: list[GraphNode]
    edges: list[GraphEdge]
    node_count: int
    edge_count: int


def build_knowledge_graph(
    *,
    strategy_weights: Mapping[str, Mapping[str, float]],
    sector_of: Callable[[str], str],
    etf_holdings: Mapping[str, Mapping[str, float]] | None = None,
    returns: pd.DataFrame | None = None,
    corr_threshold: float = 0.70,
    compliance_statuses: Mapping[str, str] | None = None,
) -> KnowledgeGraphSnapshot:
    """Build a typed financial knowledge graph across strategies, assets, sectors, and status."""
    nodes: dict[str, GraphNode] = {}
    edges: list[GraphEdge] = []
    instruments: set[str] = set()

    def ensure_node(node_id: str, kind: NodeKind, label: str) -> None:
        if node_id not in nodes:
            nodes[node_id] = GraphNode(id=node_id, kind=kind, label=label)

    for strat_name, weights in sorted(strategy_weights.items()):
        s_id = f"strategy:{strat_name}"
        ensure_node(s_id, "strategy", strat_name)
        for raw_sym, weight in sorted(weights.items()):
            w = float(weight)
            if w == 0.0:
                continue
            sym = raw_sym.upper()
            i_id = f"instrument:{sym}"
            ensure_node(i_id, "instrument", sym)
            instruments.add(sym)
            edges.append(
                GraphEdge(
                    source=s_id,
                    target=i_id,
                    kind="holds",
                    weight=w,
                    detail=f"{strat_name} holds {sym} at {w:.1%}",
                )
            )

    if etf_holdings:
        for raw_etf, members in sorted(etf_holdings.items()):
            etf = raw_etf.upper()
            if etf not in instruments:
                continue
            etf_id = f"instrument:{etf}"
            for raw_member, share in sorted(members.items()):
                sh = float(share)
                if sh == 0.0:
                    continue
                member = raw_member.upper()
                m_id = f"instrument:{member}"
                ensure_node(m_id, "instrument", member)
                instruments.add(member)
                edges.append(
                    GraphEdge(
                        source=etf_id,
                        target=m_id,
                        kind="etf_constituent",
                        weight=sh,
                        detail=f"{etf} contains {member} ({sh:.1%})",
                    )
                )

    for sym in sorted(instruments):
        i_id = f"instrument:{sym}"
        sector = sector_of(sym) or "Unclassified"
        sec_id = f"sector:{sector}"
        ensure_node(sec_id, "sector", sector)
        edges.append(
            GraphEdge(
                source=i_id,
                target=sec_id,
                kind="belongs_to",
                weight=1.0,
                detail=f"{sym} belongs to {sector}",
            )
        )
        if compliance_statuses:
            status = compliance_statuses.get(sym)
            if status:
                c_id = f"compliance:{status}"
                ensure_node(c_id, "compliance_status", status)
                edges.append(
                    GraphEdge(
                        source=i_id,
                        target=c_id,
                        kind="compliance_verdict",
                        weight=1.0,
                        detail=f"{sym} status is {status}",
                    )
                )

    if returns is not None and not returns.empty:
        upper = returns.copy()
        upper.columns = pd.Index([str(c).upper() for c in upper.columns])
        present = sorted(sym for sym in instruments if sym in upper.columns)
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                a, b = present[i], present[j]
                aligned = pd.concat(
                    [upper[a].astype(float).rename("a"), upper[b].astype(float).rename("b")],
                    axis=1,
                    join="inner",
                ).dropna()
                if len(aligned) < 10:
                    continue
                if (
                    float(aligned["a"].std(ddof=1)) <= 1e-12
                    or float(aligned["b"].std(ddof=1)) <= 1e-12
                ):
                    continue
                corr = float(aligned["a"].corr(aligned["b"]))
                if np.isfinite(corr) and abs(corr) >= corr_threshold:
                    edges.append(
                        GraphEdge(
                            source=f"instrument:{a}",
                            target=f"instrument:{b}",
                            kind="correlated_with",
                            weight=corr,
                            detail=f"corr={corr:+.2f}",
                        )
                    )

    node_list = sorted(nodes.values(), key=lambda n: n.id)
    return KnowledgeGraphSnapshot(
        nodes=node_list,
        edges=edges,
        node_count=len(node_list),
        edge_count=len(edges),
    )


def blast_radius(
    graph: KnowledgeGraphSnapshot,
    source_id: str,
    *,
    max_hops: int = 2,
) -> list[ImpactExposure]:
    """Traverse undirected graph neighborhood from `source_id` up to `max_hops`."""
    node_map = {node.id: node for node in graph.nodes}
    if source_id not in node_map or max_hops < 1:
        return []

    adj: dict[str, list[tuple[str, float]]] = {}
    for edge in graph.edges:
        adj.setdefault(edge.source, []).append((edge.target, edge.weight))
        adj.setdefault(edge.target, []).append((edge.source, edge.weight))

    visited: set[str] = {source_id}
    queue: deque[tuple[str, int, list[str], float]] = deque([(source_id, 0, [source_id], 1.0)])
    exposures: list[ImpactExposure] = []

    while queue:
        current, hops, path, weight = queue.popleft()
        if hops >= max_hops:
            continue
        for nxt, edge_w in adj.get(current, []):
            if nxt in visited or nxt not in node_map:
                continue
            visited.add(nxt)
            new_path = [*path, nxt]
            new_weight = float(weight * edge_w)
            exposures.append(
                ImpactExposure(
                    target_id=nxt,
                    target_kind=node_map[nxt].kind,
                    hops=hops + 1,
                    path=new_path,
                    propagated_weight=new_weight,
                )
            )
            queue.append((nxt, hops + 1, new_path, new_weight))

    exposures.sort(key=lambda item: (-abs(item.propagated_weight), item.hops, item.target_id))
    return exposures
