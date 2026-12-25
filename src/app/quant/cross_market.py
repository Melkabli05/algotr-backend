"""Cross-Market Intelligence capturing correlations, lead-lag dynamics, and risk rotation."""

from collections.abc import Sequence
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

RiskRegime = Literal["risk_on", "neutral", "risk_off"]


class CrossMarketPair(BaseModel, frozen=True):
    """Cross-asset relationship diagnostics between two instruments."""

    asset_a: str
    asset_b: str
    corr_20d: float
    corr_60d: float
    lead_lag_1d_corr: float
    vol_ratio: float


class CrossMarketSnapshot(BaseModel, frozen=True):
    """Point-in-time summary of cross-market correlation stress and risk appetite."""

    as_of: date
    assets: list[str]
    avg_corr_20d: float
    avg_corr_60d: float
    correlation_stress: bool
    pairs: list[CrossMarketPair]
    momentum_20d: dict[str, float]
    risk_regime: RiskRegime


def _safe_corr(a: pd.Series, b: pd.Series) -> float:
    if len(a) < 2 or float(a.std(ddof=1)) <= 1e-12 or float(b.std(ddof=1)) <= 1e-12:
        return 0.0
    val = float(a.corr(b))
    return 0.0 if not np.isfinite(val) else val


def _as_of_date(index: pd.Index) -> date:
    last = index[-1]
    if isinstance(last, pd.Timestamp):
        return date(last.year, last.month, last.day)
    if isinstance(last, date):
        return last
    parsed = pd.Timestamp(str(last))
    return date(parsed.year, parsed.month, parsed.day)


def analyze_cross_market(
    closes: pd.DataFrame,
    *,
    risk_assets: Sequence[str] | None = None,
    defensive_assets: Sequence[str] | None = None,
) -> CrossMarketSnapshot:
    """Summarize pairwise cross-asset correlation shifts, 1d lead-lag, and risk rotation."""
    if closes.empty:
        return CrossMarketSnapshot(
            as_of=date.today(),
            assets=[],
            avg_corr_20d=0.0,
            avg_corr_60d=0.0,
            correlation_stress=False,
            pairs=[],
            momentum_20d={},
            risk_regime="neutral",
        )

    upper = closes.copy()
    upper.columns = pd.Index([str(c).upper() for c in upper.columns])
    assets = [str(c) for c in upper.columns]
    returns = upper.pct_change().dropna(how="all")

    momentum_20d: dict[str, float] = {}
    for sym in assets:
        s = upper[sym].dropna().astype(float)
        if len(s) >= 21 and float(s.iloc[-21]) > 0.0:
            momentum_20d[sym] = float(s.iloc[-1] / s.iloc[-21] - 1.0)
        else:
            momentum_20d[sym] = 0.0

    pairs: list[CrossMarketPair] = []
    for i in range(len(assets)):
        for j in range(i + 1, len(assets)):
            a_name, b_name = assets[i], assets[j]
            aligned = pd.concat(
                [returns[a_name].rename("a"), returns[b_name].rename("b")],
                axis=1,
                join="inner",
            ).dropna()
            if len(aligned) < 20:
                continue
            c20 = _safe_corr(aligned["a"].iloc[-20:], aligned["b"].iloc[-20:])
            c60 = (
                _safe_corr(aligned["a"].iloc[-60:], aligned["b"].iloc[-60:])
                if len(aligned) >= 60
                else c20
            )
            lead_lag = _safe_corr(
                aligned["a"].iloc[:-1].reset_index(drop=True),
                aligned["b"].iloc[1:].reset_index(drop=True),
            )
            vol_a = float(aligned["a"].iloc[-20:].std(ddof=1))
            vol_b = float(aligned["b"].iloc[-20:].std(ddof=1))
            vol_ratio = float(vol_a / vol_b) if vol_b > 1e-12 else 0.0
            pairs.append(
                CrossMarketPair(
                    asset_a=a_name,
                    asset_b=b_name,
                    corr_20d=c20,
                    corr_60d=c60,
                    lead_lag_1d_corr=lead_lag,
                    vol_ratio=vol_ratio,
                )
            )

    avg_20 = float(np.mean([p.corr_20d for p in pairs])) if pairs else 0.0
    avg_60 = float(np.mean([p.corr_60d for p in pairs])) if pairs else 0.0
    corr_stress = bool(pairs and (avg_20 >= 0.70 or (avg_20 - avg_60) >= 0.25))

    risk_keys = [s.upper() for s in (risk_assets or ("SPUS", "HLAL", "UMMA", "BTC/USD"))]
    def_keys = [s.upper() for s in (defensive_assets or ("SPSK", "GLDM", "SGOV", "SHY"))]
    risk_moms = [momentum_20d[k] for k in risk_keys if k in momentum_20d]
    def_moms = [momentum_20d[k] for k in def_keys if k in momentum_20d]

    risk_regime: RiskRegime = "neutral"
    if risk_moms and def_moms:
        spread = float(np.mean(risk_moms) - np.mean(def_moms))
        if spread > 0.02:
            risk_regime = "risk_on"
        elif spread < -0.02:
            risk_regime = "risk_off"

    return CrossMarketSnapshot(
        as_of=_as_of_date(upper.index),
        assets=assets,
        avg_corr_20d=avg_20,
        avg_corr_60d=avg_60,
        correlation_stress=corr_stress,
        pairs=pairs,
        momentum_20d=momentum_20d,
        risk_regime=risk_regime,
    )
