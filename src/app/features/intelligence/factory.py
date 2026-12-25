"""Strategy Research Factory: reproducible out-of-sample experiments and automated verdicts.

Evaluates a candidate `StrategySpec` using strictly chronological train/test separation,
net transaction costs, deflated Sharpe ratio, benchmark attribution, and causal regime
breakdown. Rejects weak strategies automatically against explicit `AcceptanceThresholds`.
"""

from typing import Literal

import empyrical
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.features.systematic import backtest, signals
from app.features.systematic.schemas import StrategySpec
from app.quant import attribution, validation
from app.quant.attribution import RegimePerformance

TRADING_DAYS = 252


class AcceptanceThresholds(BaseModel, frozen=True):
    """Objective statistical acceptance criteria for promoting a research candidate."""

    min_oos_sharpe: float = 0.50
    max_drawdown: float = 0.25
    min_dsr: float = 0.90
    max_pbo: float = 0.50
    min_oos_days: int = 60
    require_beat_benchmark: bool = False


class ExperimentRequest(BaseModel, frozen=True):
    """Payload requesting an automated research-factory experiment."""

    strategy_name: str | None = None
    spec: StrategySpec | None = None
    benchmark: str = "SPUS"
    train_fraction: float = Field(default=0.60, ge=0.20, le=0.85)
    # Deprecated client hint; the API derives the trial count from the persistent registry.
    trials: int = Field(default=1, ge=1)
    thresholds: AcceptanceThresholds = Field(default_factory=AcceptanceThresholds)
    archive_on_reject: bool = False
    hypothesis: str | None = None


class ExperimentVerdict(BaseModel, frozen=True):
    """Reproducible out-of-sample scorecard and automated approve/reject decision."""

    strategy_name: str
    approved: bool
    verdict: Literal["approved", "rejected", "inconclusive"]
    oos_days: int
    net_sharpe: float
    net_cagr: float
    max_drawdown: float
    turnover_annual: float
    deflated_sharpe: float
    pbo: float | None
    trial_count: int = 0
    benchmark_alpha_annual: float
    benchmark_beta: float
    information_ratio: float
    regime_breakdown: list[RegimePerformance]
    reasons: list[str]
    prior_graveyard_hits: int = 0
    archived_graveyard_id: str | None = None


def _causal_regimes(closes: pd.Series) -> pd.Series:
    """Classify each bar strictly causally into volatile / trending / ranging regimes."""
    rets = closes.pct_change()
    vol20 = rets.rolling(20).std(ddof=1)
    med120 = vol20.rolling(120, min_periods=20).median()
    ret60 = closes.pct_change(60)
    labels: list[str] = []
    for v, m, r60 in zip(vol20.to_numpy(), med120.to_numpy(), ret60.to_numpy(), strict=True):
        if np.isfinite(v) and np.isfinite(m) and m > 0.0 and v > 1.3 * m:
            labels.append("volatile")
        elif np.isfinite(v) and np.isfinite(r60) and v > 0.0 and abs(r60) > v * np.sqrt(60.0):
            labels.append("trending")
        else:
            labels.append("ranging")
    return pd.Series(labels, index=closes.index, name="regime")


def run_experiment(
    spec: StrategySpec,
    closes: pd.DataFrame,
    *,
    opens: pd.DataFrame | None = None,
    benchmark_closes: pd.Series | None = None,
    train_fraction: float = 0.60,
    trials: int = 1,
    pbo: float | None = None,
    thresholds: AcceptanceThresholds | None = None,
) -> ExperimentVerdict:
    """Run a strictly chronological OOS experiment on `spec` and return an automated verdict."""
    cfg = thresholds or AcceptanceThresholds()
    warmup = signals.warmup_days(spec)
    full_weights = signals.weights(closes, spec)
    daily_all = backtest.daily_returns(closes, spec, opens=opens)

    # Align chronological split after warmup so OOS starts strictly after training window.
    total_bars = len(closes)
    split_pos = max(warmup, int(total_bars * train_fraction))
    if split_pos < len(closes.index):
        oos_start = closes.index[split_pos]
        oos = daily_all.loc[daily_all.index >= oos_start].dropna()
    else:
        oos = pd.Series(dtype=float)

    oos_days = len(oos)
    reasons: list[str] = []
    if oos_days < cfg.min_oos_days:
        reasons.append(f"OOS sample {oos_days} days < minimum {cfg.min_oos_days} days")

    if oos_days >= 2 and float(oos.std(ddof=1)) > 0.0:
        raw_sharpe = float(empyrical.sharpe_ratio(oos, annualization=spec.periods_per_year))
        net_sharpe = raw_sharpe if np.isfinite(raw_sharpe) else 0.0
    else:
        net_sharpe = 0.0

    if oos_days >= 2:
        raw_cagr = float(empyrical.cagr(oos, annualization=spec.periods_per_year))
        net_cagr = raw_cagr if np.isfinite(raw_cagr) else 0.0
        raw_dd = float(empyrical.max_drawdown(oos))
        max_dd = abs(raw_dd) if np.isfinite(raw_dd) else 0.0
    else:
        net_cagr = 0.0
        max_dd = 0.0

    if oos_days >= 2:
        oos_weights = full_weights.reindex(oos.index).fillna(0.0)
        turnover_annual = float(oos_weights.diff().abs().sum(axis=1).fillna(0.0).mean() * 252.0)
    else:
        turnover_annual = 0.0

    dsr = float(validation.deflated_sharpe(oos, trials=trials)) if oos_days >= 5 else 0.0
    if not np.isfinite(dsr):
        dsr = 0.0

    if benchmark_closes is not None and not benchmark_closes.empty:
        bench_series = benchmark_closes.astype(float)
    else:
        bench_series = (1.0 + closes.pct_change().mean(axis=1).fillna(0.0)).cumprod()
    bench_rets = bench_series.pct_change().dropna()
    bench_attr = attribution.benchmark_attribution(
        oos, bench_rets, periods_per_year=spec.periods_per_year
    )
    regimes = _causal_regimes(bench_series)
    regime_perf = attribution.regime_attribution(
        oos, regimes, periods_per_year=spec.periods_per_year
    )

    if net_sharpe < cfg.min_oos_sharpe:
        reasons.append(f"OOS Sharpe {net_sharpe:.2f} < minimum {cfg.min_oos_sharpe:.2f}")
    if max_dd > cfg.max_drawdown:
        reasons.append(f"Max drawdown {max_dd:.2%} > maximum {cfg.max_drawdown:.2%}")
    if trials < 2:
        reasons.append("Multiple-testing evidence unavailable: fewer than two registered trials")
    if dsr < cfg.min_dsr:
        reasons.append(f"Deflated Sharpe {dsr:.2f} < minimum {cfg.min_dsr:.2f}")
    if pbo is None:
        reasons.append(
            "PBO unavailable: a single-candidate experiment cannot estimate backtest overfitting"
        )
    elif pbo > cfg.max_pbo:
        reasons.append(f"PBO {pbo:.2f} > maximum {cfg.max_pbo:.2f}")
    if cfg.require_beat_benchmark and bench_attr.information_ratio <= 0.0:
        reasons.append(
            f"Information ratio {bench_attr.information_ratio:.2f} <= 0 (did not beat benchmark)"
        )

    inconclusive = trials < 2 or pbo is None
    approved = len(reasons) == 0
    verdict: Literal["approved", "rejected", "inconclusive"] = (
        "inconclusive" if inconclusive else "approved" if approved else "rejected"
    )
    return ExperimentVerdict(
        strategy_name=spec.name,
        approved=approved,
        verdict=verdict,
        oos_days=oos_days,
        net_sharpe=net_sharpe,
        net_cagr=net_cagr,
        max_drawdown=max_dd,
        turnover_annual=turnover_annual,
        deflated_sharpe=dsr,
        pbo=pbo,
        trial_count=trials,
        benchmark_alpha_annual=bench_attr.alpha_annual,
        benchmark_beta=bench_attr.beta,
        information_ratio=bench_attr.information_ratio,
        regime_breakdown=regime_perf,
        reasons=reasons,
    )
