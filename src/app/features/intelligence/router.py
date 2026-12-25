"""Read-only and decision-evaluation API routes for the Algotr Intelligence Core."""

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.broker import CryptoData, StockData
from app.core.database import transaction
from app.features.intelligence import copilot, counterfactual, graveyard, replay, roles, service
from app.features.intelligence import decision as decision_service
from app.features.intelligence import factory as research_factory
from app.features.intelligence.copilot import CopilotAnswer, CopilotQuestion
from app.features.intelligence.counterfactual import CounterfactualOutcome
from app.features.intelligence.decision import DecisionRequest, TradeDecision
from app.features.intelligence.factory import ExperimentRequest, ExperimentVerdict
from app.features.intelligence.graveyard import GraveyardEntry, GraveyardRecordRequest
from app.features.intelligence.replay import ReplayManifest
from app.features.intelligence.roles import RoleDispatchRequest, RoleDispatchResult
from app.features.intelligence.service import AllocateRequest, EvidenceDossier, StressRequest
from app.features.systematic import backtest
from app.features.systematic.catalog import STRATEGIES
from app.features.systematic.schemas import StrategySpec
from app.quant import (
    capacity,
    conformal,
    cross_market,
    dna,
    history,
    marketplace,
    opportunities,
    scenarios,
    tail_risk,
)
from app.quant.attribution import StressReport
from app.quant.capacity import CapacityReport
from app.quant.conformal import ExecutionCostEstimate
from app.quant.cross_market import CrossMarketSnapshot
from app.quant.dna import SimilarityPair, StrategyDNA
from app.quant.marketplace import CapitalProposal, MarketplaceAllocation
from app.quant.opportunities import Opportunity
from app.quant.portfolio_engine import SleeveAllocation
from app.quant.regime_engine import RegimeSnapshot
from app.quant.scenarios import DigitalTwinReport
from app.quant.tail_risk import CopulaTailDependence, EvtTailEstimate

router = APIRouter(prefix="/intelligence", tags=["intelligence"])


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
        return research_factory.run_experiment(
            spec,
            prices.closes,
            opens=prices.opens,
            benchmark_closes=benchmark_closes,
            train_fraction=request.train_fraction,
            trials=request.trials,
            thresholds=request.thresholds,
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
        decided = decision_service.recent_decisions(connection, limit=request.limit)
        symbols = sorted({item.instrument.upper() for item in decided})
        closes = history.cached_closes(stocks, crypto, symbols) if symbols else pd.DataFrame()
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
