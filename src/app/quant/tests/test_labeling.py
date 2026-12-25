import numpy as np
import pandas as pd
import pytest

from app.quant.labeling import (
    MetaLabelFilter,
    TripleBarrierConfig,
    meta_label_targets,
    triple_barrier_labels,
)


def test_triple_barrier_detects_profit_take_and_stop_loss() -> None:
    dates = pd.bdate_range("2025-01-01", periods=60)
    # 30 bars of mild oscillation so vol is non-zero and predictable, then sharp rally.
    base = 100.0 + np.sin(np.arange(30) * 0.5) * 0.5
    rally = base[-1] * np.cumprod(np.full(15, 1.02))
    selloff = rally[-1] * np.cumprod(np.full(15, 0.97))
    prices = pd.Series(np.concatenate([base, rally, selloff]), index=dates)

    cfg = TripleBarrierConfig(horizon_days=5, pt_mult=1.5, sl_mult=1.5, vol_window=10)
    labels = triple_barrier_labels(prices, cfg)
    assert list(labels.columns) == ["label", "event_return", "exit_date", "barrier"]
    assert 1.0 in set(labels["label"].dropna())
    assert -1.0 in set(labels["label"].dropna())
    assert pd.isna(labels["label"].iloc[-1])


def test_triple_barrier_time_barrier_on_flat_series() -> None:
    dates = pd.bdate_range("2025-01-01", periods=40)
    prices = pd.Series(np.full(40, 100.0), index=dates)
    cfg = TripleBarrierConfig(horizon_days=5, pt_mult=2.0, sl_mult=2.0, vol_window=10)
    labels = triple_barrier_labels(prices, cfg)
    bar_idx = 20
    assert labels["label"].iloc[bar_idx] == 0.0
    assert labels["barrier"].iloc[bar_idx] == "time"
    assert labels["event_return"].iloc[bar_idx] == pytest.approx(0.0)


def test_meta_label_targets_filters_inactive_primary_signals() -> None:
    dates = pd.bdate_range("2025-01-01", periods=4)
    side = pd.Series([1, 0, -1, 1], index=dates)
    ret = pd.Series([0.02, 0.05, -0.03, -0.01], index=dates)
    meta = meta_label_targets(side, ret)
    assert list(meta.index) == [dates[0], dates[2], dates[3]]
    assert list(meta.to_numpy()) == [1, 1, 0]


def test_meta_label_filter_separates_signal_and_sizes_bets() -> None:
    rng = np.random.default_rng(42)
    n = 300
    x = rng.normal(0.0, 1.0, size=(n, 2))
    logits = 2.5 * x[:, 0] - 1.5 * x[:, 1]
    y = (logits > 0.0).astype(int)

    model = MetaLabelFilter(l2=0.5).fit(x[:200], y[:200])
    probs = model.predict_proba(x[200:])
    assert np.all((probs > 0.0) & (probs < 1.0))
    preds = (probs >= 0.5).astype(int)
    accuracy = float(np.mean(preds == y[200:]))
    assert accuracy > 0.90

    sizes = MetaLabelFilter.bet_size(np.array([0.2, 0.5, 0.75, 1.0]))
    np.testing.assert_allclose(sizes, [0.0, 0.0, 0.5, 1.0])


def test_meta_label_filter_handles_constant_target_and_unfitted_guard() -> None:
    x = np.array([[1.0], [2.0], [3.0]])
    with pytest.raises(RuntimeError, match="must be fitted"):
        MetaLabelFilter().predict_proba(x)

    constant = MetaLabelFilter().fit(x, np.ones(3))
    np.testing.assert_allclose(constant.predict_proba(x), [1.0, 1.0, 1.0])
