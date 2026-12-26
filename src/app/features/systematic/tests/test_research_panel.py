"""Synthetic fixtures verify mechanics only; no historical performance is asserted."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import jobs
from app.features.systematic.challengers import Config
from app.features.systematic.research_panel import build_panel
from app.quant.research_allocation import optimize


def input_frames(sessions: int = 35, decision_index: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    opens = pd.date_range("2024-01-01T14:30:00Z", periods=sessions, freq="B")
    bars = pd.DataFrame(
        [
            {
                "security_id": symbol,
                "open_at": stamp,
                "close_at": stamp + pd.Timedelta(hours=6),
                "available_at": stamp + pd.Timedelta(hours=7),
                "open": 100 + i * step,
                "close": 101 + i * step,
                "volume": 1000,
            }
            for symbol, step in (("market", 1), ("asset", 2))
            for i, stamp in enumerate(opens)
        ]
    )
    membership = pd.DataFrame(
        [
            {
                "decision_at": opens[decision_index] + pd.Timedelta(hours=8),
                "available_at": opens[decision_index],
                "security_id": "asset",
                "eligible": True,
            }
        ]
    )
    return bars, membership


def test_panel_causal_features_and_labels() -> None:
    bars, membership = input_frames()
    facts = pd.DataFrame(
        [
            {
                "security_id": "asset",
                "available_at": "2024-01-01T00:00:00Z",
                "feature_fund_quality": 2.0,
            },
            {
                "security_id": "asset",
                "available_at": "2024-02-20T00:00:00Z",
                "feature_fund_quality": 99.0,
            },
        ]
    )
    first = build_panel(
        bars,
        membership,
        benchmark="market",
        horizon=5,
        provenance="test fixture",
        fundamentals=facts,
    )
    row = first.frame.iloc[0]
    assert row["feature_fund_quality"] == 2
    assert row["forward_excess_return"] == pytest.approx(162 / 152 - 131 / 126)
    assert row["label_available_at"] > row["decision_at"]
    assert first.manifest["trading_eligible"] is False
    bars.loc[bars["open_at"] > row["decision_at"], "close"] *= 20
    second = build_panel(
        bars,
        membership,
        benchmark="market",
        horizon=5,
        provenance="test fixture",
        fundamentals=facts,
    )
    features = [c for c in first.frame if c.startswith("feature_")]
    pd.testing.assert_frame_equal(first.frame[features], second.frame[features])
    assert first.manifest["source_sha256"] != second.manifest["source_sha256"]


def test_panel_rejects_missing_outcome_and_future_membership() -> None:
    bars, membership = input_frames()
    last = bars.loc[bars["security_id"] == "asset"].index[31]
    with pytest.raises(ValueError, match="unresolved label"):
        build_panel(bars.drop(last), membership, benchmark="market", horizon=5, provenance="test")
    membership["available_at"] = membership["decision_at"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="eligibility"):
        build_panel(bars, membership, benchmark="market", horizon=5, provenance="test")


def test_missing_current_bar_not_forward_filled() -> None:
    bars, membership = input_frames()
    i = bars.loc[bars["security_id"] == "asset"].index[25]
    bars.loc[i, "available_at"] = membership.iloc[0]["decision_at"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="missing current close"):
        build_panel(bars, membership, benchmark="market", horizon=5, provenance="test")


def test_allocator_cash_caps_and_forced_exit() -> None:
    names = ["a", "b", "c"]
    history = pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (60, 3)), columns=names)
    args = (
        pd.Series([0.02, 0.01, 1.0], index=names),
        history,
        pd.Series([0.2, 0.1, 0.2], index=names),
        pd.Series([True, True, False], index=names),
        pd.Series([0.4, 0.4, 0.4], index=names),
    )
    result = optimize(*args, max_turnover=0.5, min_cash=0.3, cost_bps=10, risk_aversion=1)
    assert result.weights["c"] == 0
    assert result.weights.between(0, 0.4).all()
    assert result.cash >= 0.3 - 1e-8
    assert result.turnover <= 0.5 + 1e-8
    assert result.weights.sum() + result.cash + result.estimated_cost == pytest.approx(1)
    with pytest.raises(ValueError, match="Infeasible"):
        optimize(*args, max_turnover=0.1, min_cash=0.3, cost_bps=10, risk_aversion=1)


def test_generated_manifest_detects_tampering(tmp_path: Path) -> None:
    bars, membership = input_frames()
    panel = build_panel(
        bars, membership, benchmark="market", horizon=5, provenance="synthetic fixture"
    )
    path = tmp_path / "panel.csv"
    cfg = Config(model="elastic-net", since=date(2024, 3, 1), provenance="synthetic fixture")
    panel.frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="manifest is required"):
        jobs.verify_panel_manifest(path, cfg, required=True)
    path.with_suffix(".json").write_text(json.dumps(panel.manifest))
    jobs.verify_panel_manifest(path, cfg, required=True)
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest mismatch"):
        jobs.verify_panel_manifest(path, cfg, required=True)


def test_fundamental_ttl_uses_observation_not_late_ingestion() -> None:
    bars, membership = input_frames()
    facts = pd.DataFrame(
        [
            {
                "security_id": "asset",
                "available_at": "2024-02-01T00:00:00Z",
                "observation_date": "2020-01-01",
                "feature_fund_quality": 2.0,
            }
        ]
    )
    panel = build_panel(
        bars,
        membership,
        benchmark="market",
        horizon=5,
        provenance="test",
        fundamentals=facts,
    )
    assert pd.isna(panel.frame.iloc[0]["feature_fund_quality"])


def test_regime_features_use_only_benchmark_history_at_decision() -> None:
    bars, membership = input_frames(sessions=145, decision_index=130)
    first = build_panel(
        bars, membership, benchmark="market", horizon=5, provenance="test", regime_features=True
    )
    bars.loc[bars["open_at"] > membership.iloc[0]["decision_at"], "close"] *= 4
    second = build_panel(
        bars, membership, benchmark="market", horizon=5, provenance="test", regime_features=True
    )
    columns = [name for name in first.frame if name.startswith("feature_regime_")]
    assert first.frame[columns].notna().all().all()
    pd.testing.assert_frame_equal(first.frame[columns], second.frame[columns])
    assert first.frame.loc[
        0,
        [
            "feature_regime_trending",
            "feature_regime_ranging",
            "feature_regime_volatile",
        ],
    ].sum() == pytest.approx(1)
