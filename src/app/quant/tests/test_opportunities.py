import numpy as np
import pandas as pd

from app.quant.opportunities import scan_opportunities


def test_scan_opportunities_detects_all_five_signal_kinds() -> None:
    rng = np.random.default_rng(7)
    n = 140
    dates = pd.bdate_range("2025-01-01", periods=n)

    # 1. Volatility expansion: long calm baseline, sharp wild spike in last 10 sessions.
    calm = rng.normal(0.0, 0.004, size=130)
    wild = np.array([0.05, -0.05, 0.06, -0.05, 0.06, -0.06, 0.05, -0.05, 0.06, -0.06])
    vol_exp = 100.0 * np.cumprod(1.0 + np.concatenate([calm, wild]))

    # 2. Momentum shift: steady decline then noisy rally so ret20 > 0 > ret60 and vol20 > 0.
    down = np.full(120, -0.012) + rng.normal(0.0, 0.002, size=120)
    up = np.full(20, 0.015) + rng.normal(0.0, 0.002, size=20)
    mom = 100.0 * np.cumprod(1.0 + np.concatenate([down, up]))

    # 3. Mean reversion: flat noisy series then sharp jump on final day (> 3 std from 20d SMA).
    mr_rets = rng.normal(0.0, 0.003, size=n)
    mr_rets[-1] = 0.08
    mr = 100.0 * np.cumprod(1.0 + mr_rets)

    # 4. Correlation break: tracks BENCH for 115 days, then turns strongly negative for 25 days.
    bench_rets = rng.normal(0.0005, 0.01, size=n)
    bench = 100.0 * np.cumprod(1.0 + bench_rets)
    cb_rets = np.concatenate(
        [bench_rets[:115] + rng.normal(0.0, 0.001, size=115), -bench_rets[115:] * 1.2]
    )
    corr_brk = 100.0 * np.cumprod(1.0 + cb_rets)

    # 5. Volume anomaly: steady baseline around 100k +/- 5k, then spike to 300k on final day.
    vol_base = 100_000.0 + rng.normal(0.0, 5_000.0, size=n)
    vol_spike = vol_base.copy()
    vol_spike[-1] = 300_000.0

    closes = pd.DataFrame(
        {
            "VOLX": vol_exp,
            "MOM": mom,
            "MR": mr,
            "CORR": corr_brk,
            "BENCH": bench,
        },
        index=dates,
    )
    volumes = pd.DataFrame(
        {
            "VOLX": vol_base,
            "MOM": vol_base,
            "MR": vol_spike,
            "CORR": vol_base,
            "BENCH": vol_base,
        },
        index=dates,
    )

    first = scan_opportunities(
        closes, volumes=volumes, benchmark_col="BENCH", min_history=60, top_k=20
    )
    second = scan_opportunities(
        closes, volumes=volumes, benchmark_col="BENCH", min_history=60, top_k=20
    )
    assert first == second

    kinds = {item.kind for item in first}
    assert {
        "volatility_expansion",
        "momentum_shift",
        "mean_reversion",
        "volume_anomaly",
        "correlation_break",
    }.issubset(kinds)

    # Sorted descending by score * confidence.
    strengths = [item.score * item.confidence for item in first]
    assert strengths == sorted(strengths, reverse=True)
    for item in first:
        assert 0.0 <= item.score <= 1.0
        assert 0.0 <= item.confidence <= 1.0
        assert item.evidence


def test_scan_opportunities_skips_short_history_and_respects_top_k() -> None:
    dates = pd.bdate_range("2025-01-01", periods=30)
    closes = pd.DataFrame({"SHORT": np.linspace(100.0, 130.0, 30)}, index=dates)
    assert scan_opportunities(closes, min_history=60) == []

    rng = np.random.default_rng(17)
    long_dates = pd.bdate_range("2025-01-01", periods=90)
    long_closes = pd.DataFrame(
        {
            "A": 100.0
            * np.cumprod(
                1.0
                + np.concatenate(
                    [
                        np.full(70, -0.008) + rng.normal(0.0, 0.002, size=70),
                        np.full(20, 0.02) + rng.normal(0.0, 0.002, size=20),
                    ]
                )
            ),
            "B": 100.0
            * np.cumprod(
                1.0
                + np.concatenate(
                    [
                        np.full(70, 0.008) + rng.normal(0.0, 0.002, size=70),
                        np.full(20, -0.02) + rng.normal(0.0, 0.002, size=20),
                    ]
                )
            ),
        },
        index=long_dates,
    )
    assert len(scan_opportunities(long_closes, top_k=10)) >= 2
    limited = scan_opportunities(long_closes, top_k=1)
    assert len(limited) == 1


def test_scan_opportunities_constant_series_emits_no_warnings() -> None:
    import warnings

    dates = pd.bdate_range("2025-01-01", periods=100)
    const = pd.DataFrame({"A": np.full(100, 100.0), "B": np.full(100, 50.0)}, index=dates)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        assert scan_opportunities(const) == []
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
