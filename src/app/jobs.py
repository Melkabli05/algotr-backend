import argparse
import hashlib
import json
import logging
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import truststore

from app.core import audit
from app.core.broker import (
    get_crypto_data_client,
    get_news_client,
    get_stock_data_client,
    get_trading_client,
)
from app.core.database import engine as db_engine
from app.core.settings import get_settings
from app.features.lifecycle.service import Lifecycle
from app.features.scanner import backfill, lists
from app.features.scanner.news import NewsFeed, NewsRepository, NewsStore
from app.features.scanner.pg_stores import PostgresNewsRepository, PostgresSentimentStore
from app.features.scanner.sentiment import Scorer, assert_pinned_finbert_license
from app.features.scanner.service import ROOT, Scanner
from app.features.systematic import (
    agent_lab,
    challengers,
    execution_calibration,
    research,
    research_export,
    research_panel,
)
from app.features.systematic.catalog import STRATEGIES
from app.quant import history

logger = logging.getLogger(__name__)

RESULTS = Path("/results")


def backtest(name: str, results: Path) -> Path:
    """Backtest one catalog strategy and keep the result as a file of the results volume."""
    spec = STRATEGIES[name]
    found = research.research(get_stock_data_client(), get_crypto_data_client(), spec)
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = results / f"{name}-{stamp}.json"
    path.write_text(found.model_dump_json(indent=2))
    logger.info("Backtest of %s written to %s", name, path)
    return path


def lifecycle() -> int:
    """The scheduled research run: record today's decisions and apply every lifecycle gate."""
    manager = Lifecycle(
        lambda spec: history.cached_prices(
            get_stock_data_client(), get_crypto_data_client(), spec.universe
        )
    )
    moves = manager.evaluate()
    for move in moves:
        logger.info(
            "%s moved %s to %s: %s", move.strategy, move.from_stage, move.to_stage, move.reason
        )
    return len(moves)


def check_sentiment_license() -> None:
    settings = get_settings()
    assert_pinned_finbert_license(
        settings.sentiment_model_repo,
        environment=settings.environment,
        allow_noncommercial=settings.allow_noncommercial_models,
    )


def scanner() -> Scanner:
    check_sentiment_license()
    backend = get_settings().state_backend
    headlines: NewsRepository
    if backend == "postgres":
        pg_engine = db_engine()
        headlines = PostgresNewsRepository(pg_engine)
        scorer = Scorer(headlines, store=PostgresSentimentStore(pg_engine))
    else:
        sqlite_news = NewsStore(ROOT / "news.sqlite")
        headlines = sqlite_news
        scorer = Scorer(sqlite_news)
    return Scanner(
        get_trading_client(),
        get_stock_data_client(),
        news=NewsFeed(get_news_client(), headlines),
        sentiment=scorer,
    )


def evaluate() -> dict[str, bool]:
    """Judge the agents and their ensemble by the gates, with the market's headline mood."""
    backend = get_settings().state_backend
    log_store = (
        audit.audit_log("postgres", db_engine())
        if backend == "postgres"
        else audit.audit_log("local")
    )
    outcome = agent_lab.evaluate(
        get_stock_data_client(),
        get_crypto_data_client(),
        log_store,
        agent_lab.AiConfig(kronos=(agent_lab.KRONOS_DIR / "revision.json").exists()),
        mood=scanner(),
    )
    return {group.name: group.verdict.eligible for group in outcome.groups}


def verify_panel_manifest(path: Path, config: challengers.Config, *, required: bool) -> None:
    manifest_path = path.with_suffix(".json")
    if config.task() != "challenger_panel":
        return
    if not manifest_path.is_file():
        if required:
            raise ValueError("Blocked by data: generated research panel manifest is required")
        return
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("schema_version") != 1
        or manifest.get("trading_eligible") is not False
        or manifest.get("panel_sha256") != hashlib.sha256(path.read_bytes()).hexdigest()
        or manifest.get("horizon_sessions") != config.horizon
        or manifest.get("provenance") != config.provenance
    ):
        raise ValueError("Research panel manifest mismatch")


def evaluate_benchmark(args: argparse.Namespace) -> Path:
    config = challengers.Config(
        model="elastic-net",
        since=args.since,
        provenance=args.provenance,
        seed=args.seed,
        lookback_days=args.lookback_days,
        embargo_days=args.embargo_days,
        horizon=args.horizon,
    )
    verify_panel_manifest(args.input, config, required=True)
    backend = get_settings().state_backend
    log_store = audit.audit_log(backend, db_engine() if backend == "postgres" else None)
    outcomes = challengers.benchmark_panel(config, pd.read_csv(args.input), log_store)
    results: Path = args.results
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = results / f"ai-benchmark-{stamp}.json"
    path.write_text(
        json.dumps(
            {
                "trading_eligible": False,
                "panel_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                "config": config.model_dump(mode="json", exclude={"model"}),
                "outcomes": {
                    name: result.model_dump(mode="json") for name, result in outcomes.items()
                },
            },
            indent=2,
        )
    )
    return path


def evaluate_challenger(args: argparse.Namespace) -> Path:
    config = challengers.Config.model_validate(
        {key: value for key, value in vars(args).items() if key in challengers.Config.model_fields}
    )
    backend = get_settings().state_backend
    log_store = audit.audit_log(backend, db_engine() if backend == "postgres" else None)
    verify_panel_manifest(args.input, config, required=False)
    outcome = challengers.evaluate(config, pd.read_csv(args.input), log_store)
    if outcome.status != "ok":
        raise RuntimeError(outcome.error or "AI challenger evaluation failed")
    results: Path = args.results
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = results / f"ai-{config.model}-{stamp}.json"
    path.write_text(outcome.model_dump_json(indent=2))
    return path


def calibrate_execution(args: argparse.Namespace) -> Path:
    report = execution_calibration.calibrate(
        pd.read_csv(args.input),
        cutoff=args.cutoff,
        as_of=args.as_of,
        provenance=args.provenance,
    )
    results: Path = args.results
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = results / f"execution-calibration-{stamp}.json"
    path.write_text(json.dumps(report, indent=2))
    return path


def export_quality(args: argparse.Namespace) -> Path:
    # SELECT only. The user-supplied crosswalk is required, never inferred from today's lists.
    with db_engine().connect() as connection:
        frame = research_export.export_quality(
            connection, pd.read_csv(args.mapping, dtype=str), availability=args.availability
        )
    results: Path = args.results
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = results / f"quality-vintages-{stamp}.csv"
    frame.to_csv(path, index=False)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "source": "platform.research_data:sec_edgar:quality_snapshot",
                "availability": args.availability,
                "provenance": args.provenance,
                "mapping_sha256": hashlib.sha256(args.mapping.read_bytes()).hexdigest(),
                "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": len(frame),
                "trading_eligible": False,
            },
            indent=2,
        )
    )
    return path


def materialize_panel(args: argparse.Namespace) -> Path:
    panel = research_panel.build_panel(
        pd.read_csv(args.bars, dtype={"security_id": str}),
        pd.read_csv(args.membership, dtype={"security_id": str}),
        benchmark=args.benchmark,
        horizon=args.horizon,
        provenance=args.provenance,
        regime_features=args.regime_features,
        fundamentals=(
            pd.read_csv(args.fundamentals, dtype={"security_id": str})
            if args.fundamentals
            else None
        ),
    )
    results: Path = args.results
    results.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = results / f"panel-{stamp}.csv"
    panel.frame.to_csv(path, index=False)
    path.with_suffix(".json").write_text(json.dumps(panel.manifest, indent=2))
    return path


def news_backfill(since: date) -> dict[str, int]:
    """Fetch the Shariah-listed stocks' headlines back to `since`, then score them with FinBERT."""
    check_sentiment_license()
    headlines = NewsStore(ROOT / "news.sqlite")
    feed = NewsFeed(get_news_client(), headlines)
    members = {s for snap in lists.current(lists.SOURCES, ROOT / "lists") for s in snap.symbols}
    symbols = sorted(members | {"SPUS", "HLAL"})
    today = datetime.now(UTC).date()
    added = backfill.backfill(feed, symbols, since, today, report=logger.info)
    return {"added": added, "scored": Scorer(headlines).score_new()}


def sentiment_uncertainty() -> dict[str, float | int | None]:
    """Measure the uncertainty of every headline scored before it was kept, then calibrate
    the gate on all of them."""
    check_sentiment_license()
    scorer = Scorer(NewsStore(ROOT / "news.sqlite"))
    measured = 0
    while done := scorer.measure():
        measured += done
        logger.info(json.dumps({"measured": measured}))
    return {"measured": measured, "tau": scorer.store.gate()}


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    truststore.inject_into_ssl()
    STRATEGIES.refresh()
    parser = argparse.ArgumentParser(prog="python -m app.jobs")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("backtest", help="Backtest one strategy into the results volume")
    one.add_argument("strategy", choices=sorted(STRATEGIES))
    one.add_argument("--results", type=Path, default=RESULTS)
    commands.add_parser("lifecycle", help="Apply the lifecycle's gates now")
    commands.add_parser("ai-evaluate", help="Judge the agents by the gates (about 80 minutes)")
    challenger = commands.add_parser("ai-challenger", help="Offline, research-only AI evaluation")
    challenger.add_argument("model", choices=sorted(challengers.MODELS))
    challenger.add_argument("--input", type=Path, required=True)
    challenger.add_argument("--since", type=date.fromisoformat, required=True)
    challenger.add_argument("--provenance", required=True)
    challenger.add_argument("--results", type=Path, default=RESULTS)
    challenger.add_argument("--seed", type=int, default=1)
    challenger.add_argument("--lookback-days", type=int, default=1095)
    challenger.add_argument("--embargo-days", type=int, default=5)
    challenger.add_argument("--horizon", type=int, choices=(1, 5, 21), default=5)
    challenger.add_argument("--context", type=int, default=256)
    challenger.add_argument("--model-path", type=Path)
    challenger.add_argument("--artifact-sha256")
    challenger.add_argument("--artifact-revision")
    challenger.add_argument("--artifact-cutoff", type=date.fromisoformat)
    challenger.add_argument("--cost-bps", type=float, default=5)
    challenger.add_argument("--timesteps", type=int, default=30000)
    challenger.add_argument("--training-data-license")
    benchmark = commands.add_parser("ai-benchmark", help="Audit all tabular challengers offline")
    benchmark.add_argument("--input", type=Path, required=True)
    benchmark.add_argument("--since", type=date.fromisoformat, required=True)
    benchmark.add_argument("--provenance", required=True)
    benchmark.add_argument("--results", type=Path, default=RESULTS)
    benchmark.add_argument("--seed", type=int, default=1)
    benchmark.add_argument("--lookback-days", type=int, default=1095)
    benchmark.add_argument("--embargo-days", type=int, default=5)
    benchmark.add_argument("--horizon", type=int, choices=(1, 5, 21), default=5)
    calibration = commands.add_parser(
        "ai-calibrate-execution", help="Calibrate observed fill costs"
    )
    calibration.add_argument("--input", type=Path, required=True)
    calibration.add_argument("--cutoff", type=datetime.fromisoformat, required=True)
    calibration.add_argument("--as-of", type=datetime.fromisoformat, required=True)
    calibration.add_argument("--provenance", required=True)
    calibration.add_argument("--results", type=Path, default=RESULTS)
    quality = commands.add_parser("ai-export-quality", help="Export mapped SEC quality vintages")
    quality.add_argument("--mapping", type=Path, required=True)
    quality.add_argument("--availability", choices=("ingested", "filing"), default="ingested")
    quality.add_argument("--provenance", required=True)
    quality.add_argument("--results", type=Path, default=RESULTS)
    panel = commands.add_parser("ai-panel", help="Build a point-in-time research panel")
    panel.add_argument("--bars", type=Path, required=True)
    panel.add_argument("--membership", type=Path, required=True)
    panel.add_argument("--fundamentals", type=Path)
    panel.add_argument("--benchmark", required=True)
    panel.add_argument("--horizon", type=int, choices=(1, 5, 21), default=5)
    panel.add_argument("--provenance", required=True)
    panel.add_argument("--results", type=Path, default=RESULTS)
    panel.add_argument("--regime-features", action="store_true")
    news = commands.add_parser("news-backfill", help="Fetch and score past headlines")
    news.add_argument("--since", type=date.fromisoformat, default=date(2020, 5, 1))
    commands.add_parser(
        "sentiment-uncertainty",
        help="Measure FinBERT's uncertainty on past headlines and calibrate the gate (~75 min)",
    )
    args = parser.parse_args(argv)
    if args.command == "backtest":
        logger.info(json.dumps({"result": str(backtest(args.strategy, args.results))}))
    elif args.command == "lifecycle":
        logger.info(json.dumps({"moves": lifecycle()}))
    elif args.command == "ai-evaluate":
        logger.info(json.dumps({"eligible": evaluate()}))
    elif args.command == "ai-challenger":
        logger.info(json.dumps({"result": str(evaluate_challenger(args))}))
    elif args.command == "ai-benchmark":
        logger.info(json.dumps({"result": str(evaluate_benchmark(args))}))
    elif args.command == "ai-calibrate-execution":
        logger.info(json.dumps({"result": str(calibrate_execution(args))}))
    elif args.command == "ai-export-quality":
        logger.info(json.dumps({"result": str(export_quality(args))}))
    elif args.command == "ai-panel":
        logger.info(json.dumps({"result": str(materialize_panel(args))}))
    elif args.command == "sentiment-uncertainty":
        logger.info(json.dumps(sentiment_uncertainty()))
    else:
        logger.info(json.dumps(news_backfill(args.since)))


if __name__ == "__main__":
    main()
