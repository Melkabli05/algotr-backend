"""Market Opportunity Scanner detecting anomalies and regime shifts across eligible universes.

Evaluates five strictly causal detectors on the final session of a price (and optional volume)
panel: volatility expansion, momentum shift, mean reversion, volume anomaly, and correlation
break. Returns ranked `Opportunity` records with evidence, direction, score, confidence, and
expected holding horizon.
"""

from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

TRADING_DAYS = 252
OpportunityKind = Literal[
    "volatility_expansion",
    "momentum_shift",
    "mean_reversion",
    "volume_anomaly",
    "correlation_break",
]


class Opportunity(BaseModel, frozen=True):
    """Ranked market anomaly or structural shift observed on the latest session."""

    symbol: str
    kind: OpportunityKind
    direction: Literal[-1, 0, 1]
    score: float
    z_score: float
    confidence: float
    expected_holding_days: int
    annual_volatility: float
    evidence: list[str]
    as_of: date


def _score_and_confidence(magnitude: float) -> tuple[float, float]:
    abs_mag = abs(float(magnitude))
    score = float(np.clip(abs_mag / 4.0, 0.0, 1.0))
    confidence = float(np.clip(1.0 - np.exp(-abs_mag / 2.0), 0.0, 1.0))
    return score, confidence


def _as_of_date(index: pd.Index) -> date:
    last = index[-1]
    if isinstance(last, pd.Timestamp):
        return date(last.year, last.month, last.day)
    if isinstance(last, date):
        return last
    parsed = pd.Timestamp(str(last))
    return date(parsed.year, parsed.month, parsed.day)


def scan_opportunities(
    closes: pd.DataFrame,
    *,
    volumes: pd.DataFrame | None = None,
    benchmark_col: str | None = None,
    min_history: int = 60,
    top_k: int = 20,
) -> list[Opportunity]:
    """Scan the final session of `closes` (and optional `volumes`) for ranked opportunities."""
    if closes.empty or top_k <= 0:
        return []

    upper_closes = closes.copy()
    upper_closes.columns = pd.Index([str(c).upper() for c in upper_closes.columns])
    upper_volumes: pd.DataFrame | None = None
    if volumes is not None and not volumes.empty:
        upper_volumes = volumes.copy()
        upper_volumes.columns = pd.Index([str(c).upper() for c in upper_volumes.columns])

    returns = upper_closes.pct_change()
    bench_key = benchmark_col.upper() if benchmark_col is not None else None
    has_explicit_bench = bench_key is not None and bench_key in returns.columns
    as_of = _as_of_date(upper_closes.index)

    found: list[Opportunity] = []
    for sym in upper_closes.columns:
        close = upper_closes[sym].dropna().astype(float)
        if len(close) < min_history:
            continue
        sym_rets = close.pct_change().dropna()
        if len(sym_rets) < max(20, min_history - 1):
            continue

        vol10_s = sym_rets.rolling(10).std(ddof=1)
        vol20_s = sym_rets.rolling(20).std(ddof=1)
        vol60_s = sym_rets.rolling(60).std(ddof=1)
        vol20 = float(vol20_s.iloc[-1]) if pd.notna(vol20_s.iloc[-1]) else 0.0
        ann_vol = float(vol20 * np.sqrt(TRADING_DAYS)) if vol20 > 0.0 else 0.0

        # 1. Volatility expansion: vol10 / vol60 >= 1.5 and ratio z-score >= 1.5
        if len(sym_rets) >= 60:
            ratio = (vol10_s / vol60_s.where(vol60_s > 1e-12)).dropna()
            if len(ratio) >= 20:
                last_ratio = float(ratio.iloc[-1])
                ratio_tail = ratio.iloc[-60:]
                ratio_std = float(ratio_tail.std(ddof=1))
                ratio_z = (
                    float((last_ratio - ratio_tail.mean()) / ratio_std)
                    if ratio_std > 1e-12
                    else 0.0
                )
                if last_ratio >= 1.5 and ratio_z >= 1.5:
                    score, conf = _score_and_confidence(ratio_z)
                    found.append(
                        Opportunity(
                            symbol=str(sym),
                            kind="volatility_expansion",
                            direction=0,
                            score=score,
                            z_score=ratio_z,
                            confidence=conf,
                            expected_holding_days=10,
                            annual_volatility=ann_vol,
                            evidence=[
                                f"10d/60d vol ratio {last_ratio:.2f}x (z={ratio_z:.2f})",
                                f"20d annualized vol {ann_vol:.1%}",
                            ],
                            as_of=as_of,
                        )
                    )

        # 2. Momentum shift: 20d return opposes 60d return with strong normalized impulse
        if len(close) >= 61 and vol20 > 1e-12:
            ret20 = float(close.iloc[-1] / close.iloc[-21] - 1.0)
            ret60 = float(close.iloc[-1] / close.iloc[-61] - 1.0)
            if (ret20 > 0.0 > ret60) or (ret20 < 0.0 < ret60):
                z_mom = float(ret20 / (vol20 * np.sqrt(20.0)))
                if abs(z_mom) >= 1.25:
                    direction: Literal[-1, 0, 1] = 1 if ret20 > 0.0 else -1
                    score, conf = _score_and_confidence(z_mom)
                    found.append(
                        Opportunity(
                            symbol=str(sym),
                            kind="momentum_shift",
                            direction=direction,
                            score=score,
                            z_score=z_mom,
                            confidence=conf,
                            expected_holding_days=20,
                            annual_volatility=ann_vol,
                            evidence=[
                                f"20d return {ret20:+.2%} diverges from 60d return {ret60:+.2%}",
                                f"Normalized 20d impulse z={z_mom:+.2f}",
                            ],
                            as_of=as_of,
                        )
                    )

        # 3. Mean reversion: close stretched >= 2 std from 20d SMA
        if len(close) >= 20:
            window20 = close.iloc[-20:]
            sma20 = float(window20.mean())
            std20 = float(window20.std(ddof=1))
            if std20 > 1e-12:
                z_mr = float((close.iloc[-1] - sma20) / std20)
                if abs(z_mr) >= 2.0:
                    mr_dir: Literal[-1, 0, 1] = -1 if z_mr > 0.0 else 1
                    score, conf = _score_and_confidence(z_mr)
                    found.append(
                        Opportunity(
                            symbol=str(sym),
                            kind="mean_reversion",
                            direction=mr_dir,
                            score=score,
                            z_score=z_mr,
                            confidence=conf,
                            expected_holding_days=5,
                            annual_volatility=ann_vol,
                            evidence=[
                                f"Close {close.iloc[-1]:.2f} vs 20d SMA {sma20:.2f} "
                                f"(z={z_mr:+.2f})",
                            ],
                            as_of=as_of,
                        )
                    )

        # 4. Volume anomaly: volume z-score >= 2.5 vs trailing 20 sessions
        if upper_volumes is not None and sym in upper_volumes.columns:
            vol_s = upper_volumes[sym].dropna().astype(float)
            if len(vol_s) >= 21:
                baseline = vol_s.iloc[-21:-1]
                mean_v = float(baseline.mean())
                std_v = float(baseline.std(ddof=1))
                if std_v > 1e-12:
                    z_vol = float((vol_s.iloc[-1] - mean_v) / std_v)
                    if z_vol >= 2.5:
                        last_ret = float(sym_rets.iloc[-1])
                        v_dir: Literal[-1, 0, 1] = (
                            1 if last_ret > 0.0 else (-1 if last_ret < 0.0 else 0)
                        )
                        score, conf = _score_and_confidence(z_vol)
                        found.append(
                            Opportunity(
                                symbol=str(sym),
                                kind="volume_anomaly",
                                direction=v_dir,
                                score=score,
                                z_score=z_vol,
                                confidence=conf,
                                expected_holding_days=5,
                                annual_volatility=ann_vol,
                                evidence=[
                                    f"Volume z-score {z_vol:+.2f} vs prior 20 sessions",
                                    f"Latest session return {last_ret:+.2%}",
                                ],
                                as_of=as_of,
                            )
                        )

        # 5. Correlation break: |corr20 - corr60| >= 0.35 vs benchmark or peer basket
        bench_series: pd.Series | None = None
        bench_label = ""
        if has_explicit_bench and bench_key is not None and bench_key != sym:
            bench_series = returns[bench_key]
            bench_label = bench_key
        elif upper_closes.shape[1] >= 2:
            others = [col for col in returns.columns if col != sym]
            if others:
                bench_series = returns[others].mean(axis=1)
                bench_label = "peer basket"

        if bench_series is not None:
            aligned = pd.concat(
                [returns[sym].rename("s"), bench_series.rename("b")],
                axis=1,
                join="inner",
            ).dropna()
            if len(aligned) >= 60:
                s20, b20 = aligned["s"].iloc[-20:], aligned["b"].iloc[-20:]
                s60, b60 = aligned["s"].iloc[-60:], aligned["b"].iloc[-60:]
                if (
                    float(s20.std(ddof=1)) > 1e-12
                    and float(b20.std(ddof=1)) > 1e-12
                    and float(s60.std(ddof=1)) > 1e-12
                    and float(b60.std(ddof=1)) > 1e-12
                ):
                    c20 = float(s20.corr(b20))
                    c60 = float(s60.corr(b60))
                else:
                    c20, c60 = float("nan"), float("nan")
                if np.isfinite(c20) and np.isfinite(c60):
                    delta_c = abs(c20 - c60)
                    if delta_c >= 0.35:
                        z_corr = float(delta_c / 0.15)
                        score, conf = _score_and_confidence(z_corr)
                        found.append(
                            Opportunity(
                                symbol=str(sym),
                                kind="correlation_break",
                                direction=0,
                                score=score,
                                z_score=z_corr,
                                confidence=conf,
                                expected_holding_days=15,
                                annual_volatility=ann_vol,
                                evidence=[
                                    f"20d corr {c20:+.2f} vs 60d corr {c60:+.2f} "
                                    f"against {bench_label} (delta={delta_c:.2f})",
                                ],
                                as_of=as_of,
                            )
                        )

    found.sort(key=lambda item: (item.score * item.confidence, abs(item.z_score)), reverse=True)
    return found[:top_k]
