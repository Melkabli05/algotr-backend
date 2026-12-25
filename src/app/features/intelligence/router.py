"""Read-only API routes exposing Regime, Allocation, Stress Testing, and Evidence Diagnostics."""

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.core.broker import CryptoData, StockData
from app.core.database import transaction
from app.features.intelligence import service
from app.features.intelligence.service import AllocateRequest, EvidenceDossier, StressRequest
from app.features.systematic import backtest
from app.features.systematic.catalog import STRATEGIES
from app.quant import history
from app.quant.attribution import StressReport
from app.quant.portfolio_engine import SleeveAllocation
from app.quant.regime_engine import RegimeSnapshot

router = APIRouter(prefix="/intelligence", tags=["intelligence"])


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


@router.get("/evidence")
def get_evidence(limit: int = Query(default=10, ge=1, le=50)) -> EvidenceDossier:
    """Retrieve a read-only diagnostic dossier grounded in persisted platform state."""
    with transaction() as connection:
        return service.collect_evidence(connection, limit=limit)
