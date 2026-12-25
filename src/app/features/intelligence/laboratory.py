"""Digital Market Laboratory: fair head-to-head strategy competition on identical market data."""

from collections.abc import Sequence

import empyrical
import numpy as np
import pandas as pd
from pydantic import BaseModel

from app.features.intelligence import replay
from app.features.systematic import backtest, signals
from app.features.systematic.schemas import StrategySpec
from app.quant import dna, validation
from app.quant.dna import SimilarityPair


class CompetitorScore(BaseModel, frozen=True):
    """Standardized scorecard for one strategy competing in the Digital Market Laboratory."""

    rank: int
    strategy_name: str
    net_sharpe: float
    net_cagr: float
    max_drawdown: float
    annual_turnover: float
    deflated_sharpe: float
    final_equity: float
    total_orders: int
    manifest_sha256: str


class LaboratoryReport(BaseModel, frozen=True):
    """Ranked competition results plus pairwise behavioral clone warnings."""

    competitors: list[CompetitorScore]
    winner: str | None
    clone_pairs: list[SimilarityPair]
    common_start: str
    common_end: str
    sessions: int
    fee_bps: float
    initial_equity: float
    pbo: float | None = None
    trial_count: int = 0


def run_laboratory(
    specs: Sequence[StrategySpec],
    closes: pd.DataFrame,
    *,
    opens: pd.DataFrame | None = None,
    fee_bps: float = 10.0,
    initial_equity: float = 100_000.0,
    clone_threshold: float = 0.85,
    trial_count: int | None = None,
) -> LaboratoryReport:
    """Evaluate competing strategies on identical dates, costs, and initial capital."""
    if not specs:
        raise ValueError("At least one strategy spec is required")
    if closes.empty:
        raise ValueError("closes must not be empty")

    max_warmup = max(signals.warmup_days(spec) for spec in specs)
    if len(closes) <= max_warmup + 2:
        raise ValueError(
            f"Need more than {max_warmup + 2} sessions for fair comparison; got {len(closes)}"
        )

    # Use the persistent platform-wide rule registry when supplied; never undercount
    # the experiment history by counting only the candidates in this one request.
    trials = max(len(specs), trial_count or 0)
    ordered_closes = closes.sort_index()
    ordered_opens = opens.sort_index() if opens is not None and not opens.empty else None
    common_index = ordered_closes.index[max_warmup:]

    raw_scores: list[CompetitorScore] = []
    returns_map: dict[str, pd.Series] = {}

    for spec in specs:
        uniform = spec.model_copy(update={"fee_bps": float(fee_bps)})
        rets_all = backtest.daily_returns(ordered_closes, uniform, opens=ordered_opens)
        rets = rets_all.reindex(common_index).fillna(0.0).astype(float)
        returns_map[uniform.name] = rets

        w = signals.weights(ordered_closes, uniform).reindex(common_index).fillna(0.0)
        turnover = float(w.diff().abs().sum(axis=1).fillna(0.0).mean() * uniform.periods_per_year)

        std = float(rets.std(ddof=1)) if len(rets) >= 2 else 0.0
        sharpe = (
            float(empyrical.sharpe_ratio(rets, annualization=uniform.periods_per_year))
            if std > 1e-12
            else 0.0
        )
        cagr = float(empyrical.cagr(rets, annualization=uniform.periods_per_year))
        max_dd = abs(float(empyrical.max_drawdown(rets)))
        dsr = float(validation.deflated_sharpe(rets, trials=trials)) if len(rets) >= 5 else 0.0

        manifest = replay.deterministic_replay(
            uniform,
            ordered_closes,
            opens=ordered_opens,
            initial_equity=initial_equity,
        )
        raw_scores.append(
            CompetitorScore(
                rank=0,
                strategy_name=uniform.name,
                net_sharpe=sharpe if np.isfinite(sharpe) else 0.0,
                net_cagr=cagr if np.isfinite(cagr) else 0.0,
                max_drawdown=max_dd if np.isfinite(max_dd) else 0.0,
                annual_turnover=turnover if np.isfinite(turnover) else 0.0,
                deflated_sharpe=dsr if np.isfinite(dsr) else 0.0,
                final_equity=manifest.final_equity,
                total_orders=manifest.total_orders,
                manifest_sha256=manifest.manifest_sha256,
            )
        )

    raw_scores.sort(key=lambda s: (s.deflated_sharpe, s.net_sharpe), reverse=True)
    ranked = [item.model_copy(update={"rank": idx}) for idx, item in enumerate(raw_scores, start=1)]
    winner = ranked[0].strategy_name if ranked and ranked[0].net_sharpe > 0.0 else None
    return_matrix = pd.DataFrame(returns_map).dropna(how="any")
    pbo = (
        validation.probability_of_overfitting(return_matrix)
        if return_matrix.shape[1] >= 2 and len(return_matrix) >= validation.PBO_PARTITIONS * 2
        else None
    )
    clone_pairs = dna.detect_clones(pd.DataFrame(returns_map), clone_threshold=clone_threshold)

    return LaboratoryReport(
        competitors=ranked,
        winner=winner,
        clone_pairs=clone_pairs,
        common_start=pd.Timestamp(common_index[0]).date().isoformat(),
        common_end=pd.Timestamp(common_index[-1]).date().isoformat(),
        sessions=len(common_index),
        fee_bps=float(fee_bps),
        initial_equity=float(initial_equity),
        pbo=pbo,
        trial_count=trials,
    )
