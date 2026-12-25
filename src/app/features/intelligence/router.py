"""Read-only and decision-evaluation API routes for the Algotr Intelligence Core."""

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.core.broker import CryptoData, StockData
from app.core.database import transaction
from app.features.intelligence import decision as decision_service
from app.features.intelligence import service
from app.features.intelligence.decision import DecisionRequest, TradeDecision
from app.features.intelligence.service import AllocateRequest, EvidenceDossier, StressRequest
from app.features.systematic import backtest
from app.features.systematic.catalog import STRATEGIES
from app.quant import history, scenarios
from app.quant.attribution import StressReport
from app.quant.portfolio_engine import SleeveAllocation
from app.quant.regime_engine import RegimeSnapshot
from app.quant.scenarios import DigitalTwinReport

router = APIRouter(prefix="/intelligence", tags=["intelligence"])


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
