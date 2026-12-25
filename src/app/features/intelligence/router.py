"""Read-only and decision-evaluation API routes for the Algotr Intelligence Core."""

from datetime import UTC, date, datetime
from typing import Literal
from uuid import UUID

import empyrical
import numpy as np
import pandas as pd
import sqlalchemy as sa
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from app.core.broker import CryptoData, StockData
from app.core.database import transaction
from app.core.tables import compliance, decisions, strategy_trials
from app.features.intelligence import (
    copilot,
    counterfactual,
    graveyard,
    laboratory,
    portfolios,
    replay,
    roles,
    service,
)
from app.features.intelligence import decision as decision_service
from app.features.intelligence import factory as research_factory
from app.features.intelligence.copilot import CopilotAnswer, CopilotQuestion
from app.features.intelligence.counterfactual import CounterfactualOutcome
from app.features.intelligence.decision import DecisionRequest, TradeDecision
from app.features.intelligence.factory import ExperimentRequest, ExperimentVerdict
from app.features.intelligence.graveyard import GraveyardEntry, GraveyardRecordRequest
from app.features.intelligence.laboratory import LaboratoryReport
from app.features.intelligence.portfolios import (
    PortfolioCreateRequest,
    PortfolioPolicyCheck,
    PortfolioProfile,
)
from app.features.intelligence.replay import ReplayManifest
from app.features.intelligence.roles import RoleDispatchRequest, RoleDispatchResult
from app.features.intelligence.service import AllocateRequest, EvidenceDossier, StressRequest
from app.features.risk.sectors import SectorMap
from app.features.systematic import backtest, ensemble, execution_trace, signals
from app.features.systematic.catalog import STRATEGIES, backfill_trials, record_trial
from app.features.systematic.schemas import StrategySpec
from app.quant import (
    capacity,
    conformal,
    cross_market,
    dna,
    events,
    history,
    knowledge_graph,
    marketplace,
    opportunities,
    scenarios,
    tail_risk,
    uncertainty,
)
from app.quant.attribution import StressReport
from app.quant.capacity import CapacityReport
from app.quant.conformal import ExecutionCostEstimate
from app.quant.cross_market import CrossMarketSnapshot
from app.quant.dna import SimilarityPair, StrategyDNA
from app.quant.events import EventStudyResult
from app.quant.knowledge_graph import ImpactExposure, KnowledgeGraphSnapshot
from app.quant.marketplace import CapitalProposal, MarketplaceAllocation
from app.quant.opportunities import Opportunity
from app.quant.portfolio_engine import SleeveAllocation
from app.quant.regime_engine import RegimeSnapshot
from app.quant.scenarios import CashFlowPlan, DigitalTwinReport
from app.quant.tail_risk import CopulaTailDependence, EvtTailEstimate
from app.quant.uncertainty import UncertaintyAssessment

router = APIRouter(prefix="/intelligence", tags=["intelligence"])


class EventStudyRequest(BaseModel, frozen=True):
    symbol: str = Field(min_length=1, max_length=32)
    benchmark: str = Field(default="SPUS", min_length=1, max_length=32)
    event_dates: list[date] = Field(min_length=1)
    estimation_window: int = Field(default=60, ge=10, le=500)
    pre_window: int = Field(default=1, ge=0, le=20)
    post_window: int = Field(default=5, ge=1, le=60)


class UncertaintyRequest(BaseModel, frozen=True):
    predictions: list[float] = Field(min_length=1)
    training_features: list[list[float]] | None = None
    point_features: list[float] | None = None
    scale: float = Field(default=0.02, gt=0.0)
    max_uncertainty: float = Field(default=0.75, gt=0.0, le=1.0)


class CashFlowRequest(BaseModel, frozen=True):
    initial_capital: float = Field(ge=0.0)
    annual_return: float
    annual_vol: float = Field(ge=0.0)
    monthly_contribution: float = 0.0
    monthly_withdrawal: float = 0.0
    reserve_ratio: float = Field(default=0.10, ge=0.0, lt=1.0)
    months: int = Field(default=36, ge=1, le=600)
    paths: int = Field(default=1000, ge=100, le=20_000)
    seed: int = 42


class KnowledgeGraphRequest(BaseModel, frozen=True):
    strategy_weights: dict[str, dict[str, float]]
    etf_holdings: dict[str, dict[str, float]] | None = None
    compliance_statuses: dict[str, str] | None = None
    corr_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    blast_from: str | None = None
    max_hops: int = Field(default=2, ge=1, le=5)


class KnowledgeGraphResponse(BaseModel, frozen=True):
    graph: KnowledgeGraphSnapshot
    blast_radius: list[ImpactExposure]


class LaboratoryRequest(BaseModel, frozen=True):
    strategies: list[str] = Field(min_length=1)
    fee_bps: float = Field(default=10.0, ge=0.0, le=500.0)
    initial_equity: float = Field(default=100_000.0, gt=0.0)
    clone_threshold: float = Field(default=0.85, ge=0.0, le=1.0)


class PortfolioPolicyRequest(BaseModel, frozen=True):
    strategy: str = Field(min_length=1, max_length=64)
    proposed_weight: float = Field(ge=0.0, le=1.0)
    current_gross: float = Field(ge=0.0, le=1.0)


class SelectStrategiesRequest(BaseModel, frozen=True):
    strategies: list[str] = Field(min_length=1)
    method: Literal["bma", "thompson"] = "bma"
    benchmark: str = Field(default="SPUS", min_length=1, max_length=32)
    floor: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = 42


class SelectStrategiesResponse(BaseModel, frozen=True):
    method: Literal["bma", "thompson"]
    current_regime: str
    weights: dict[str, float]
    regime_observations: int


class DnaRequest(BaseModel, frozen=True):
    strategies: list[str] = Field(min_length=1)
    clone_threshold: float = Field(default=0.85, ge=0.0, le=1.0)


class DnaResponse(BaseModel, frozen=True):
    profiles: list[StrategyDNA]
    similarities: list[SimilarityPair]


class CapacityRequest(BaseModel, frozen=True):
    gross_sharpe: float
    annual_vol: float = Field(gt=0.0)
    annual_turnover: float = Field(ge=0.0)
    adv_notional: float = Field(gt=0.0)
    spread_bps: float = Field(default=5.0, ge=0.0)
    commission_bps: float = Field(default=0.0, ge=0.0)
    impact_coeff: float = Field(default=0.10, ge=0.0)
    max_participation: float = Field(default=0.05, gt=0.0, le=1.0)


class MarketplaceRequest(BaseModel, frozen=True):
    proposals: list[CapitalProposal] = Field(min_length=1)
    total_capital_usd: float = Field(ge=0.0)
    max_strategy_share: float = Field(default=0.40, gt=0.0, le=1.0)
    max_uncertainty: float = Field(default=0.80, gt=0.0, le=1.0)
    min_net_sharpe: float = 0.20
    correlations: dict[str, dict[str, float]] | None = None


class CrossMarketRequest(BaseModel, frozen=True):
    symbols: list[str] = Field(min_length=2)
    risk_assets: list[str] | None = None
    defensive_assets: list[str] | None = None


class CounterfactualRequest(BaseModel, frozen=True):
    horizon_days: int = Field(default=5, ge=1, le=60)
    delay_days: int = Field(default=1, ge=1, le=10)
    limit: int = Field(default=20, ge=1, le=100)


class ReplayRequest(BaseModel, frozen=True):
    strategy_name: str | None = None
    spec: StrategySpec | None = None
    initial_equity: float = Field(default=100_000.0, gt=0.0)


class TailRiskRequest(BaseModel, frozen=True):
    symbol: str = Field(min_length=1, max_length=32)
    benchmark: str = Field(default="SPUS", min_length=1, max_length=32)
    threshold_quantile: float = Field(default=0.90, ge=0.50, lt=0.99)
    tail_quantile: float = Field(default=0.05, ge=0.01, le=0.25)


class TailRiskResponse(BaseModel, frozen=True):
    symbol: str
    benchmark: str
    evt: EvtTailEstimate
    dependence: CopulaTailDependence


class ExecutionCostRequest(BaseModel, frozen=True):
    symbol: str = Field(min_length=1, max_length=32)
    order_notional: float = Field(ge=0.0)
    adv_notional: float = Field(gt=0.0)
    daily_vol: float | None = Field(default=None, ge=0.0)
    spread_bps: float = Field(default=5.0, ge=0.0)
    commission_bps: float = Field(default=0.0, ge=0.0)
    impact_coeff: float = Field(default=0.10, ge=0.0)


class OpportunitiesRequest(BaseModel, frozen=True):
    symbols: list[str] = Field(min_length=1)
    benchmark: str | None = None
    min_history: int = Field(default=60, ge=20, le=500)
    top_k: int = Field(default=20, ge=1, le=100)


class OpportunitiesSnapshot(BaseModel, frozen=True):
    """Canonical server-derived opportunity scan with explicit freshness metadata."""

    generated_at: datetime
    data_as_of: date | None
    benchmark: str
    universe_size: int
    opportunities: list[Opportunity]


class CommandCenterSnapshot(BaseModel, frozen=True):
    benchmark: str
    regime: RegimeSnapshot | None
    evidence: EvidenceDossier
    active_breaker_count: int
    recent_rejection_count: int
    recent_drift_count: int
    recent_decision_count: int


class DigitalTwinRequest(BaseModel, frozen=True):
    weights: dict[str, float]
    horizon_days: int = Field(default=21, ge=1, le=252)
    paths: int = Field(default=2000, ge=100, le=20_000)
    loss_limit: float | None = Field(default=0.10, gt=0.0, le=1.0)
    max_single_name: float = Field(default=0.15, gt=0.0, le=1.0)
    max_sector: float = Field(default=0.40, gt=0.0, le=1.0)
    seed: int = 42


@router.get("/regime")
def get_regime(
    stocks: StockData,
    crypto: CryptoData,
    symbol: str = Query(default="SPUS", min_length=1, max_length=32),
) -> RegimeSnapshot:
    """Detect the current market regime, volatility state, trend strength, and uncertainty."""
    name = symbol.upper()
    try:
        closes = history.cached_closes(stocks, crypto, [name])
        return service.regime_for(name, closes)
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/allocate")
def allocate_sleeves(
    stocks: StockData,
    crypto: CryptoData,
    request: AllocateRequest,
) -> SleeveAllocation:
    """Compute a diversified, regime-aware allocation across selected systematic strategies."""
    if not request.strategies:
        raise HTTPException(status_code=422, detail="At least one strategy is required")
    unknown = [name for name in request.strategies if name not in STRATEGIES]
    if unknown:
        raise HTTPException(
            status_code=422, detail=f"Unknown strategies: {', '.join(sorted(unknown))}"
        )
    series_map: dict[str, pd.Series] = {}
    try:
        for name in request.strategies:
            spec = STRATEGIES[name]
            prices = history.cached_prices(stocks, crypto, spec.universe)
            series_map[name] = backtest.daily_returns(prices.closes, spec, opens=prices.opens)
        returns_frame = pd.DataFrame(series_map)
        benchmark_closes: pd.Series | None = None
        if request.use_regime:
            bench_name = request.benchmark.upper()
            bench_df = history.cached_closes(stocks, crypto, [bench_name])
            if bench_name in bench_df.columns:
                benchmark_closes = bench_df[bench_name]
        return service.allocate_for(request, returns_frame, benchmark_closes)
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/stress")
def run_stress_test(
    stocks: StockData,
    crypto: CryptoData,
    request: StressRequest,
) -> StressReport:
    """Run shock and correlation-breakdown stress tests on portfolio weights."""
    if not request.weights:
        raise HTTPException(status_code=422, detail="weights must not be empty")
    symbols = sorted({symbol.upper() for symbol in request.weights})
    normalized = {symbol.upper(): weight for symbol, weight in request.weights.items()}
    try:
        closes = history.cached_closes(stocks, crypto, symbols)
        return service.stress_for(
            StressRequest(weights=normalized, correlation_shock=request.correlation_shock),
            closes,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/digital-twin")
def run_digital_twin(
    stocks: StockData,
    crypto: CryptoData,
    request: DigitalTwinRequest,
) -> DigitalTwinReport:
    """Simulate portfolio forward distribution, factor dominance, and standardized what-ifs."""
    if not request.weights:
        raise HTTPException(status_code=422, detail="weights must not be empty")
    symbols = sorted({symbol.upper() for symbol in request.weights})
    normalized = {symbol.upper(): weight for symbol, weight in request.weights.items()}
    try:
        closes = history.cached_closes(stocks, crypto, symbols)
        asset_returns = closes.pct_change().dropna(how="all")
        return scenarios.digital_twin(
            normalized,
            asset_returns,
            horizon_days=request.horizon_days,
            paths=request.paths,
            loss_limit=request.loss_limit,
            max_single_name=request.max_single_name,
            max_sector=request.max_sector,
            seed=request.seed,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/evaluate-decision")
def evaluate_trade_decision(
    stocks: StockData,
    crypto: CryptoData,
    request: DecisionRequest,
) -> TradeDecision:
    """Evaluate a unified TradeDecision with fail-closed Shariah, risk, and uncertainty checks."""
    symbols = sorted({request.instrument.upper()} | {s.upper() for s in request.current_weights})
    try:
        closes = history.cached_closes(stocks, crypto, symbols)
        with transaction() as connection:
            return decision_service.evaluate_decision(connection, request, closes)
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/decisions/{decision_id}/trace")
def read_decision_trace(decision_id: UUID) -> execution_trace.DecisionExecutionTrace:
    """Only explicitly linked order commands, not symbol or time matches."""
    with transaction() as connection:
        found = execution_trace.decision_trace(connection, decision_id)
    if found is None:
        raise HTTPException(status_code=404, detail="No such persisted decision")
    return found


@router.get("/decisions")
def list_decisions(limit: int = Query(default=10, ge=1, le=100)) -> list[TradeDecision]:
    """List recently persisted TradeDecision audit records."""
    with transaction() as connection:
        return decision_service.recent_decisions(connection, limit=limit)


@router.get("/evidence")
def get_evidence(limit: int = Query(default=10, ge=1, le=50)) -> EvidenceDossier:
    """Retrieve a read-only diagnostic dossier grounded in persisted platform state."""
    with transaction() as connection:
        return service.collect_evidence(connection, limit=limit)


@router.post("/opportunities")
def scan_market_opportunities(
    stocks: StockData,
    crypto: CryptoData,
    request: OpportunitiesRequest,
) -> list[Opportunity]:
    """Scan an eligible symbol list for ranked anomalies and regime shifts."""
    symbols = sorted({s.upper() for s in request.symbols})
    if request.benchmark is not None:
        bench = request.benchmark.upper()
        if bench not in symbols:
            symbols.append(bench)
    try:
        closes = history.cached_closes(stocks, crypto, symbols)
        return opportunities.scan_opportunities(
            closes,
            benchmark_col=request.benchmark,
            min_history=request.min_history,
            top_k=request.top_k,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/research-factory")
def evaluate_research_experiment(
    stocks: StockData,
    crypto: CryptoData,
    request: ExperimentRequest,
) -> ExperimentVerdict:
    """Run a chronological out-of-sample experiment and return an automated verdict."""
    if request.spec is not None:
        spec = request.spec
    elif request.strategy_name is not None:
        if request.strategy_name not in STRATEGIES:
            raise HTTPException(
                status_code=422, detail=f"Unknown strategy: {request.strategy_name}"
            )
        spec = STRATEGIES[request.strategy_name]
    else:
        raise HTTPException(status_code=422, detail="Either spec or strategy_name is required")

    try:
        prices = history.cached_prices(stocks, crypto, spec.universe)
        benchmark_closes: pd.Series | None = None
        bench_name = request.benchmark.upper()
        if bench_name in prices.closes.columns:
            benchmark_closes = prices.closes[bench_name]
        else:
            bench_df = history.cached_closes(stocks, crypto, [bench_name])
            if bench_name in bench_df.columns:
                benchmark_closes = bench_df[bench_name]
        # Register every distinct candidate rule persistently. Client-supplied trial counts are
        # not evidence and are deliberately ignored for multiple-testing correction.
        with transaction() as connection:
            backfill_trials(connection)
            record_trial(connection, spec, "preview", spec.name)
            trial_count = int(
                connection.execute(
                    sa.select(sa.func.count()).select_from(strategy_trials)
                ).scalar_one()
            )
        verdict = research_factory.run_experiment(
            spec,
            prices.closes,
            opens=prices.opens,
            benchmark_closes=benchmark_closes,
            train_fraction=request.train_fraction,
            trials=trial_count,
            pbo=None,
            thresholds=request.thresholds,
        )
        spec_dump = spec.model_dump(mode="json")
        prior_hits = 0
        archived_id: str | None = None
        with transaction() as connection:
            prior_hits = len(graveyard.find_prior_failures(connection, spec_dump))
            if verdict.verdict == "rejected" and request.archive_on_reject:
                entry = graveyard.bury_strategy(
                    connection,
                    GraveyardRecordRequest(
                        strategy_name=spec.name,
                        hypothesis=request.hypothesis
                        or f"Research factory evaluation of {spec.name}",
                        spec=spec_dump,
                        metrics={
                            "net_sharpe": verdict.net_sharpe,
                            "net_cagr": verdict.net_cagr,
                            "max_drawdown": verdict.max_drawdown,
                            "deflated_sharpe": verdict.deflated_sharpe,
                            "turnover_annual": verdict.turnover_annual,
                        },
                        failure_reasons=verdict.reasons or ["Rejected by acceptance thresholds"],
                        retired_from="research",
                    ),
                )
                archived_id = str(entry.id)
        return verdict.model_copy(
            update={"prior_graveyard_hits": prior_hits, "archived_graveyard_id": archived_id}
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/copilot/ask")
def ask_copilot(request: CopilotQuestion) -> CopilotAnswer:
    """Answer a question strictly from persisted Postgres state with explicit citations."""
    with transaction() as connection:
        return copilot.answer_question(connection, request)


@router.get("/command-center")
def get_command_center(
    stocks: StockData,
    crypto: CryptoData,
    benchmark: str = Query(default="SPUS", min_length=1, max_length=32),
    limit: int = Query(default=10, ge=1, le=50),
) -> CommandCenterSnapshot:
    """Combined executive snapshot of regime state, risk governance, and recent decisions."""
    bench_name = benchmark.upper()
    regime: RegimeSnapshot | None = None
    try:
        closes = history.cached_closes(stocks, crypto, [bench_name])
        regime = service.regime_for(bench_name, closes)
    except (ValueError, history.NotEnoughHistoryError):
        regime = None
    with transaction() as connection:
        evidence = service.collect_evidence(connection, limit=limit)
    return CommandCenterSnapshot(
        benchmark=bench_name,
        regime=regime,
        evidence=evidence,
        active_breaker_count=len(evidence.active_breakers),
        recent_rejection_count=len(evidence.recent_rejections),
        recent_drift_count=len(evidence.recent_drift),
        recent_decision_count=len(evidence.recent_decisions),
    )


@router.post("/tail-risk")
def evaluate_tail_risk(
    stocks: StockData,
    crypto: CryptoData,
    request: TailRiskRequest,
) -> TailRiskResponse:
    """Estimate EVT (POT/GPD) tail risk and Student-t copula lower-tail dependence."""
    sym = request.symbol.upper()
    bench = request.benchmark.upper()
    symbols = sorted({sym, bench})
    try:
        closes = history.cached_closes(stocks, crypto, symbols)
        if sym not in closes.columns or bench not in closes.columns:
            raise ValueError(f"Missing close history for {sym} or {bench}")
        returns = closes.pct_change().dropna(how="all")
        evt = tail_risk.evt_pot_tail(returns[sym], threshold_quantile=request.threshold_quantile)
        dep = tail_risk.tail_dependence(
            returns[sym], returns[bench], quantile=request.tail_quantile
        )
        return TailRiskResponse(symbol=sym, benchmark=bench, evt=evt, dependence=dep)
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/execution-cost")
def estimate_order_cost(
    stocks: StockData,
    crypto: CryptoData,
    request: ExecutionCostRequest,
) -> ExecutionCostEstimate:
    """Estimate commission, half-spread, and square-root market impact for an order."""
    sym = request.symbol.upper()
    try:
        if request.daily_vol is not None:
            daily_vol = request.daily_vol
        else:
            closes = history.cached_closes(stocks, crypto, [sym])
            if sym not in closes.columns:
                raise ValueError(f"No close series available for {sym}")
            rets = closes[sym].pct_change().dropna()
            if len(rets) < 20:
                raise ValueError(f"Insufficient return history for {sym} volatility")
            daily_vol = float(rets.iloc[-20:].std(ddof=1))
        return conformal.estimate_execution_cost(
            request.order_notional,
            request.adv_notional,
            daily_vol,
            spread_bps=request.spread_bps,
            commission_bps=request.commission_bps,
            impact_coeff=request.impact_coeff,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/dna")
def compute_strategy_dna(
    stocks: StockData,
    crypto: CryptoData,
    request: DnaRequest,
) -> DnaResponse:
    """Profile Strategy DNA signatures and detect behavioral clones."""
    unknown = [name for name in request.strategies if name not in STRATEGIES]
    if unknown:
        raise HTTPException(
            status_code=422, detail=f"Unknown strategies: {', '.join(sorted(unknown))}"
        )
    profiles: list[StrategyDNA] = []
    returns_map: dict[str, pd.Series] = {}
    dna_map: dict[str, StrategyDNA] = {}
    try:
        for name in request.strategies:
            spec = STRATEGIES[name]
            prices = history.cached_prices(stocks, crypto, spec.universe)
            rets = backtest.daily_returns(prices.closes, spec, opens=prices.opens)
            profile = dna.extract_dna(name, rets, periods_per_year=spec.periods_per_year)
            profiles.append(profile)
            returns_map[name] = rets
            dna_map[name] = profile
        sims = dna.detect_clones(
            pd.DataFrame(returns_map),
            dnas=dna_map,
            clone_threshold=request.clone_threshold,
        )
        return DnaResponse(profiles=profiles, similarities=sims)
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/capacity")
def compute_capacity(request: CapacityRequest) -> CapacityReport:
    """Estimate net Sharpe decay, max practical AUM, and breakeven AUM."""
    try:
        return capacity.estimate_capacity(
            request.gross_sharpe,
            request.annual_vol,
            request.annual_turnover,
            request.adv_notional,
            spread_bps=request.spread_bps,
            commission_bps=request.commission_bps,
            impact_coeff=request.impact_coeff,
            max_participation=request.max_participation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/marketplace")
def run_marketplace(request: MarketplaceRequest) -> MarketplaceAllocation:
    """Allocate capital across competing strategy proposals discounted for uncertainty & corr."""
    try:
        return marketplace.allocate_marketplace(
            request.proposals,
            request.total_capital_usd,
            max_strategy_share=request.max_strategy_share,
            max_uncertainty=request.max_uncertainty,
            min_net_sharpe=request.min_net_sharpe,
            correlations=request.correlations,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/cross-market")
def compute_cross_market(
    stocks: StockData,
    crypto: CryptoData,
    request: CrossMarketRequest,
) -> CrossMarketSnapshot:
    """Analyze cross-asset correlation shifts, 1d lead-lag, and risk-on/risk-off rotation."""
    symbols = sorted({s.upper() for s in request.symbols})
    try:
        closes = history.cached_closes(stocks, crypto, symbols)
        return cross_market.analyze_cross_market(
            closes,
            risk_assets=request.risk_assets,
            defensive_assets=request.defensive_assets,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/counterfactual")
def run_counterfactual(
    stocks: StockData,
    crypto: CryptoData,
    request: CounterfactualRequest,
) -> list[CounterfactualOutcome]:
    """Evaluate persisted TradeDecisions against no-trade, half-size, and delayed baselines."""
    with transaction() as connection:
        rows = connection.execute(
            sa.select(decisions.c.instrument)
            .order_by(decisions.c.created.desc(), decisions.c.id.desc())
            .limit(request.limit)
        ).all()
        symbols = sorted({str(row[0]).upper() for row in rows})
        try:
            closes = history.cached_closes(stocks, crypto, symbols) if symbols else pd.DataFrame()
        except (ValueError, history.NotEnoughHistoryError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return counterfactual.analyze_counterfactuals(
            connection,
            closes,
            horizon_days=request.horizon_days,
            delay_days=request.delay_days,
            limit=request.limit,
        )


@router.post("/replay")
def run_deterministic_replay(
    stocks: StockData,
    crypto: CryptoData,
    request: ReplayRequest,
) -> ReplayManifest:
    """Replay a strategy causally and return a bit-reproducible SHA-256 execution manifest."""
    if request.spec is not None:
        spec = request.spec
    elif request.strategy_name is not None:
        if request.strategy_name not in STRATEGIES:
            raise HTTPException(
                status_code=422, detail=f"Unknown strategy: {request.strategy_name}"
            )
        spec = STRATEGIES[request.strategy_name]
    else:
        raise HTTPException(status_code=422, detail="Either spec or strategy_name is required")
    try:
        prices = history.cached_prices(stocks, crypto, spec.universe)
        return replay.deterministic_replay(
            spec,
            prices.closes,
            opens=prices.opens,
            initial_equity=request.initial_equity,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/graveyard")
def archive_failed_strategy(request: GraveyardRecordRequest) -> GraveyardEntry:
    """Archive a failed or retired strategy hypothesis into the Strategy Graveyard."""
    with transaction() as connection:
        return graveyard.bury_strategy(connection, request)


@router.get("/graveyard")
def read_graveyard(
    strategy_name: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[GraveyardEntry]:
    """List archived failed/retired hypotheses from the Strategy Graveyard."""
    with transaction() as connection:
        return graveyard.list_graveyard(connection, strategy_name=strategy_name, limit=limit)


@router.post("/agents/dispatch")
def dispatch_role_agent(request: RoleDispatchRequest) -> RoleDispatchResult:
    """Invoke a permission-scoped AI analyst role grounded solely in persisted Postgres state."""
    with transaction() as connection:
        return roles.dispatch_agent(connection, request)


@router.post("/events")
def run_event_study(
    stocks: StockData,
    crypto: CryptoData,
    request: EventStudyRequest,
) -> EventStudyResult:
    """Run a MacKinlay (1997) market-model event study over historical event dates."""
    sym = request.symbol.upper()
    bench = request.benchmark.upper()
    try:
        closes = history.cached_closes(stocks, crypto, sorted({sym, bench}))
        if sym not in closes.columns or bench not in closes.columns:
            raise ValueError(f"Missing close history for {sym} or {bench}")
        rets = closes.pct_change().dropna(how="all")
        return events.event_study(
            rets[sym],
            rets[bench],
            request.event_dates,
            estimation_window=request.estimation_window,
            pre_window=request.pre_window,
            post_window=request.post_window,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/uncertainty")
def evaluate_uncertainty(request: UncertaintyRequest) -> UncertaintyAssessment:
    """Combine ensemble prediction spread and optional Mahalanobis OOD distance."""
    try:
        ood_dist = 0.0
        feat_dim = 1
        if request.training_features is not None and request.point_features is not None:
            train = np.asarray(request.training_features, dtype=float)
            det = uncertainty.OodDetector().fit(train)
            feat_dim = det.dim_
            ood_dist = det.distance(request.point_features)
        return uncertainty.assess_uncertainty(
            request.predictions,
            ood_distance=ood_dist,
            feature_dim=feat_dim,
            scale=request.scale,
            max_uncertainty=request.max_uncertainty,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/cash-flow")
def forecast_cash_flows(request: CashFlowRequest) -> CashFlowPlan:
    """Simulate monthly portfolio balances with contributions, withdrawals, and reserve ratio."""
    try:
        return scenarios.project_cash_flows(
            request.initial_capital,
            request.annual_return,
            request.annual_vol,
            monthly_contribution=request.monthly_contribution,
            monthly_withdrawal=request.monthly_withdrawal,
            reserve_ratio=request.reserve_ratio,
            months=request.months,
            paths=request.paths,
            seed=request.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/knowledge-graph")
def compute_knowledge_graph(request: KnowledgeGraphRequest) -> KnowledgeGraphResponse:
    """Build a financial knowledge graph and optionally compute blast-radius exposures."""
    graph = knowledge_graph.build_knowledge_graph(
        strategy_weights=request.strategy_weights,
        sector_of=SectorMap().sector_of,
        etf_holdings=request.etf_holdings,
        corr_threshold=request.corr_threshold,
        compliance_statuses=request.compliance_statuses,
    )
    radius = (
        knowledge_graph.blast_radius(graph, request.blast_from, max_hops=request.max_hops)
        if request.blast_from is not None
        else []
    )
    return KnowledgeGraphResponse(graph=graph, blast_radius=radius)


@router.post("/laboratory")
def run_digital_laboratory(
    stocks: StockData,
    crypto: CryptoData,
    request: LaboratoryRequest,
) -> LaboratoryReport:
    """Run a head-to-head Digital Market Laboratory competition under identical assumptions."""
    unknown = [name for name in request.strategies if name not in STRATEGIES]
    if unknown:
        raise HTTPException(
            status_code=422, detail=f"Unknown strategies: {', '.join(sorted(unknown))}"
        )
    specs = [STRATEGIES[name] for name in request.strategies]
    universe = sorted({sym for spec in specs for sym in spec.universe})
    try:
        prices = history.cached_prices(stocks, crypto, universe)
        with transaction() as connection:
            backfill_trials(connection)
            for spec in specs:
                record_trial(connection, spec, "preview", spec.name)
            trial_count = int(
                connection.execute(
                    sa.select(sa.func.count()).select_from(strategy_trials)
                ).scalar_one()
            )
        return laboratory.run_laboratory(
            specs,
            prices.closes,
            opens=prices.opens,
            fee_bps=request.fee_bps,
            initial_equity=request.initial_equity,
            clone_threshold=request.clone_threshold,
            trial_count=trial_count,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/portfolios")
def create_portfolio_profile(request: PortfolioCreateRequest) -> PortfolioProfile:
    """Create an isolated portfolio profile with its own risk, reserve, and Shariah mandate."""
    try:
        with transaction() as connection:
            return portfolios.create_portfolio(connection, request)
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409, detail=f"Portfolio '{request.name}' already exists"
        ) from exc


@router.get("/portfolios")
def read_portfolio_profiles() -> list[PortfolioProfile]:
    """List all configured isolated portfolio mandates."""
    with transaction() as connection:
        return portfolios.list_portfolios(connection)


@router.post("/portfolios/{name}/check-policy")
def check_policy_for_portfolio(name: str, request: PortfolioPolicyRequest) -> PortfolioPolicyCheck:
    """Validate whether a proposed weight fits inside portfolio `name`'s isolated policy."""
    with transaction() as connection:
        return portfolios.check_portfolio_policy(
            connection,
            name,
            strategy=request.strategy,
            proposed_weight=request.proposed_weight,
            current_gross=request.current_gross,
        )


@router.post("/select-strategies")
def select_strategies_by_regime(
    stocks: StockData,
    crypto: CryptoData,
    request: SelectStrategiesRequest,
) -> SelectStrategiesResponse:
    """Allocate across strategies conditioned on the current regime via BMA or Thompson."""
    unknown = [name for name in request.strategies if name not in STRATEGIES]
    if unknown:
        raise HTTPException(
            status_code=422, detail=f"Unknown strategies: {', '.join(sorted(unknown))}"
        )
    returns_map: dict[str, pd.Series] = {}
    try:
        for name in request.strategies:
            spec = STRATEGIES[name]
            prices = history.cached_prices(stocks, crypto, spec.universe)
            returns_map[name] = backtest.daily_returns(prices.closes, spec, opens=prices.opens)
        bench_name = request.benchmark.upper()
        bench_df = history.cached_closes(stocks, crypto, [bench_name])
        if bench_name not in bench_df.columns:
            raise ValueError(f"No close series available for benchmark {bench_name}")
        bench_closes = bench_df[bench_name]
        regimes = research_factory._causal_regimes(bench_closes)
        current_regime = str(regimes.iloc[-1]) if not regimes.empty else "ranging"
        weights, obs = ensemble.regime_aware_select(
            pd.DataFrame(returns_map),
            regimes,
            current_regime,
            method=request.method,
            floor=request.floor,
            seed=request.seed,
        )
        return SelectStrategiesResponse(
            method=request.method,
            current_regime=current_regime,
            weights=weights,
            regime_observations=obs,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/knowledge-graph/snapshot")
def get_knowledge_graph_snapshot(
    blast_from: str | None = None,
    max_hops: int = Query(default=2, ge=1, le=5),
    corr_threshold: float = Query(default=0.70, ge=0.0, le=1.0),
) -> KnowledgeGraphResponse:
    """Build a canonical server-derived financial knowledge graph from the strategy catalog."""
    strategy_weights: dict[str, dict[str, float]] = {}
    for name, spec in sorted(STRATEGIES.items()):
        universe = [s.upper() for s in spec.universe if s.strip()]
        if not universe:
            continue
        w = 1.0 / len(universe)
        strategy_weights[name] = dict.fromkeys(universe, w)

    with transaction() as connection:
        comp_rows = connection.execute(sa.select(compliance.c.symbol, compliance.c.allowed)).all()
    compliance_statuses = {
        str(row.symbol).upper(): ("compliant" if bool(row.allowed) else "non_compliant")
        for row in comp_rows
    }

    graph = knowledge_graph.build_knowledge_graph(
        strategy_weights=strategy_weights,
        sector_of=SectorMap().sector_of,
        corr_threshold=corr_threshold,
        compliance_statuses=compliance_statuses,
    )
    radius = (
        knowledge_graph.blast_radius(graph, blast_from, max_hops=max_hops)
        if blast_from is not None
        else []
    )
    return KnowledgeGraphResponse(graph=graph, blast_radius=radius)


@router.get("/capacity/{strategy_name}")
def get_strategy_capacity(
    strategy_name: str,
    stocks: StockData,
    crypto: CryptoData,
    adv_notional: float = Query(default=10_000_000.0, gt=0.0),
    spread_bps: float = Query(default=5.0, ge=0.0),
    commission_bps: float = Query(default=0.0, ge=0.0),
    impact_coeff: float = Query(default=0.10, ge=0.0),
    max_participation: float = Query(default=0.05, gt=0.0, le=1.0),
) -> CapacityReport:
    """Compute a strategy's capacity decay envelope directly from its catalog history."""
    if strategy_name not in STRATEGIES:
        raise HTTPException(status_code=422, detail=f"Unknown strategy: {strategy_name}")
    spec = STRATEGIES[strategy_name]
    try:
        prices = history.cached_prices(stocks, crypto, spec.universe)
        rets = backtest.daily_returns(prices.closes, spec, opens=prices.opens).dropna()
        if len(rets) < 20:
            raise ValueError(f"Insufficient return history for {strategy_name}")
        annual_vol = float(rets.std(ddof=1) * np.sqrt(spec.periods_per_year))
        if not np.isfinite(annual_vol) or annual_vol <= 1e-12:
            raise ValueError(f"Zero realized volatility for {strategy_name}")
        raw_sharpe = float(empyrical.sharpe_ratio(rets, annualization=spec.periods_per_year))
        gross_sharpe = raw_sharpe if np.isfinite(raw_sharpe) else 0.0
        w = signals.weights(prices.closes, spec).fillna(0.0)
        annual_turnover = float(
            w.diff().abs().sum(axis=1).fillna(0.0).mean() * spec.periods_per_year
        )
        return capacity.estimate_capacity(
            gross_sharpe,
            annual_vol,
            annual_turnover if np.isfinite(annual_turnover) else 0.0,
            adv_notional,
            spread_bps=spread_bps,
            commission_bps=commission_bps,
            impact_coeff=impact_coeff,
            max_participation=max_participation,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/marketplace/snapshot")
def get_marketplace_snapshot(
    stocks: StockData,
    crypto: CryptoData,
    total_capital_usd: float = Query(default=100_000.0, ge=0.0),
    max_strategy_share: float = Query(default=0.40, gt=0.0, le=1.0),
    max_uncertainty: float = Query(default=0.80, gt=0.0, le=1.0),
    min_net_sharpe: float = Query(default=0.20),
) -> MarketplaceAllocation:
    """Derive strategy proposals from catalog history and run marketplace allocation."""
    stats: dict[str, tuple[float, float, float, float, float, pd.Series]] = {}
    for name, spec in sorted(STRATEGIES.items()):
        try:
            prices = history.cached_prices(stocks, crypto, spec.universe)
            rets = backtest.daily_returns(prices.closes, spec, opens=prices.opens).dropna()
            if len(rets) < 20:
                continue
            ann_vol = float(rets.std(ddof=1) * np.sqrt(spec.periods_per_year))
            if not np.isfinite(ann_vol) or ann_vol <= 1e-12:
                continue
            ann_ret = float(rets.mean() * spec.periods_per_year)
            raw_sharpe = float(empyrical.sharpe_ratio(rets, annualization=spec.periods_per_year))
            net_sharpe = raw_sharpe if np.isfinite(raw_sharpe) else 0.0
            w = signals.weights(prices.closes, spec).fillna(0.0)
            turnover = float(w.diff().abs().sum(axis=1).fillna(0.0).mean() * spec.periods_per_year)
            stats[name] = (
                ann_ret,
                ann_vol,
                net_sharpe,
                turnover if np.isfinite(turnover) else 0.0,
                float(spec.fee_bps),
                rets,
            )
        except (ValueError, history.NotEnoughHistoryError):
            continue

    if not stats:
        raise HTTPException(
            status_code=422,
            detail="No strategies had sufficient history for marketplace allocation",
        )

    returns_frame = pd.DataFrame({name: data[5] for name, data in stats.items()})
    corr_matrix = returns_frame.corr() if len(stats) >= 2 else pd.DataFrame()
    proposals: list[CapitalProposal] = []
    for name, (ann_ret, ann_vol, net_sharpe, turnover, cost_bps, _rets) in stats.items():
        if name in corr_matrix.columns and len(corr_matrix.columns) > 1:
            others = corr_matrix[name].drop(labels=[name], errors="ignore").dropna()
            avg_corr = float(np.clip(others.mean(), -1.0, 1.0)) if not others.empty else 0.0
        else:
            avg_corr = 0.0
        uncert = float(min(1.0, max(0.05, 1.0 - max(net_sharpe, 0.0) / 2.0)))
        proposals.append(
            CapitalProposal(
                strategy=name,
                expected_annual_return=ann_ret,
                expected_annual_vol=ann_vol,
                uncertainty=uncert,
                cost_bps=cost_bps,
                annual_turnover=turnover,
                liquidity_cap_usd=max(total_capital_usd, 1.0),
                requested_capital_usd=total_capital_usd * max_strategy_share,
                correlation_with_book=avg_corr,
            )
        )
    return marketplace.allocate_marketplace(
        proposals,
        total_capital_usd,
        max_strategy_share=max_strategy_share,
        max_uncertainty=max_uncertainty,
        min_net_sharpe=min_net_sharpe,
    )


@router.get("/opportunities/snapshot")
def get_opportunities_snapshot(
    stocks: StockData,
    crypto: CryptoData,
    benchmark: str = Query(default="SPUS", min_length=1, max_length=32),
    min_history: int = Query(default=60, ge=20, le=500),
    top_k: int = Query(default=20, ge=1, le=100),
) -> OpportunitiesSnapshot:
    """Scan catalog universe symbols and return ranked opportunities with freshness metadata."""
    bench_name = benchmark.upper()
    symbols = sorted(
        {sym.upper() for spec in STRATEGIES.values() for sym in spec.universe if sym.strip()}
        | {bench_name}
    )
    try:
        closes = history.cached_closes(stocks, crypto, symbols)
        found = opportunities.scan_opportunities(
            closes,
            benchmark_col=bench_name if bench_name in closes.columns else None,
            min_history=min_history,
            top_k=top_k,
        )
        data_as_of: date | None = None
        if not closes.empty:
            last_idx = closes.index[-1]
            if isinstance(last_idx, pd.Timestamp):
                data_as_of = date(last_idx.year, last_idx.month, last_idx.day)
            elif isinstance(last_idx, date):
                data_as_of = last_idx
        return OpportunitiesSnapshot(
            generated_at=datetime.now(UTC),
            data_as_of=data_as_of,
            benchmark=bench_name,
            universe_size=len(symbols),
            opportunities=found,
        )
    except (ValueError, history.NotEnoughHistoryError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
