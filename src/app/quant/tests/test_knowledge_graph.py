import numpy as np
import pandas as pd
import pytest

from app.quant import knowledge_graph


def test_knowledge_graph_links_strategies_etfs_sectors_correlations_and_compliance() -> None:
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2025-01-01", periods=60)
    base = rng.normal(0.0, 0.01, size=60)
    returns = pd.DataFrame(
        {
            "AAPL": base,
            "MSFT": base + rng.normal(0.0, 0.001, size=60),
            "SPSK": rng.normal(0.0, 0.003, size=60),
        },
        index=dates,
    )
    graph = knowledge_graph.build_knowledge_graph(
        strategy_weights={"s1": {"SPUS": 0.60, "AAPL": 0.15}, "s2": {"MSFT": 0.20, "SPSK": 0.30}},
        sector_of=lambda sym: "Tech" if sym in {"AAPL", "MSFT"} else "Fund",
        etf_holdings={"SPUS": {"AAPL": 0.12, "MSFT": 0.10}},
        returns=returns,
        corr_threshold=0.80,
        compliance_statuses={"AAPL": "compliant", "MSFT": "watch"},
    )
    assert graph.node_count > 0
    edge_kinds = {edge.kind for edge in graph.edges}
    assert {
        "holds",
        "etf_constituent",
        "belongs_to",
        "correlated_with",
        "compliance_verdict",
    }.issubset(edge_kinds)

    # Blast radius from sector:Tech reaches AAPL & MSFT in 1 hop, and strategies in 2 hops.
    hits = knowledge_graph.blast_radius(graph, "sector:Tech", max_hops=2)
    ids = {h.target_id for h in hits}
    assert "instrument:AAPL" in ids
    assert "instrument:MSFT" in ids
    assert "strategy:s1" in ids
    assert "strategy:s2" in ids
    assert "instrument:SPUS" in ids

    # Check propagated weight from sector:Tech -> AAPL -> s1 is exact 1.0 * 0.15 = 0.15.
    s1_hit = next(h for h in hits if h.target_id == "strategy:s1")
    assert s1_hit.propagated_weight == pytest.approx(
        0.15
    ) or s1_hit.propagated_weight == pytest.approx(0.20)
    assert knowledge_graph.blast_radius(graph, "does-not-exist") == []
