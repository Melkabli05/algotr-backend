# Point-in-time AI research pipeline

Research only: no broker client, live orders, promotion, or risk-gate bypass is introduced.

## Build and evaluate a panel

Provide licensed vendor exports with the following contracts:

- Bars: `security_id,open_at,close_at,available_at,open,close,volume`. Use immutable
  security identifiers, USD comparable total-return prices (including point-in-time
  corporate-action adjustments), and actual volume. The benchmark's sessions define the
  calendar; all securities must use that calendar. Supply enough history for warmup and
  forward outcomes. Do not provide today's retrospectively adjusted history as if it were
  an as-known vintage.
- Membership: `security_id,decision_at,available_at,eligible`. Complete historical snapshots,
  with an explicit true/false Shariah eligibility decision at each requested decision.
  The builder cannot independently verify the source's historical coverage or certification.
- Optional fundamentals: `security_id,available_at,feature_fund_*`. Supply each vintage's
  snapshot, including revisions at their actual availability, not latest restatements.
  The default TTL is 450 calendar days. Existing SEC ingestion can supply historical
  fact snapshots after a verified stable identifier mapping, using the read-only export:

  ```sh
  python -m app.jobs ai-export-quality --mapping security-crosswalk.csv \
    --availability filing --provenance 'verified ticker/company identifier crosswalk' \
    --results research-results
  ```

  The crosswalk has `symbol,security_id`, one-to-one for the entire study period.
  Do not map ambiguous or recycled tickers. The default `ingested` availability
  reconstructs when ALGOTr actually held the snapshot; explicit `filing` mode is a
  retrospective disclosure reconstruction, not proof that the production system had
  the fact then. The export includes source key, observation and ingestion timestamps;
  TTL also respects the original observation date. It cannot verify the vendor's
  stable-ID crosswalk or the completeness of its filings.

Use explicit timezone offsets throughout. The decision must be after benchmark close
availability and before the following session open. A label is the security's next-session
open to the open horizon sessions later, less benchmark return over the same window.
Label availability is conservatively the latest availability of those four bars. Unresolved
outcomes (including unavailable delisting returns) fail the entire build; no imputed outcome.
Current close must exist as known at the decision; missing earlier observations leave
rolling features missing. No synthetic financial inputs are generated.

```sh
python -m app.jobs ai-panel --bars bars.csv --membership membership.csv \
  --fundamentals fundamental-vintages.csv --benchmark BENCHMARK_ID \
  --horizon 5 --provenance 'licensed vendor dataset release and eligibility methodology' \
  --results research-results
python -m app.jobs ai-challenger elastic-net --input research-results/panel-TIMESTAMP.csv \
  --since YYYY-MM-DD --horizon 5 \
  --provenance 'licensed vendor dataset release and eligibility methodology'
```

The panel CSV and adjacent JSON manifest include canonical input hashes, output hash,
schema version, horizon, provenance and row count. When supplied, the manifest is
checked against the exact CSV bytes and challenger configuration. Panel challengers
now report matched momentum rank-IC comparison where the 21-session return is available.
These are prediction metrics, not tradable portfolio returns. Optional
`ai-panel --regime-features` reuses the existing HMM/GARCH engine on the last
252 benchmark sessions available at each decision (at least 120 complete sessions);
probabilities, uncertainty, trend and volatility percentile are emitted as features.
Missing history stays missing. This can be computationally expensive.

For an automated like-for-like report, substitute `ai-benchmark` for
`ai-challenger elastic-net` with the same arguments. The suite requires the
materialized manifest, runs all five tabular candidates on the same panel and
walk-forward configuration, audits each attempt, and preserves individual failures.
It never selects or promotes a model; the existing independent gates remain unchanged.

## Constrained research allocation

`app.quant.research_allocation.optimize` accepts period-matched expected returns, aligned
historical returns, prior weights, eligibility and per-name caps. It reuses diagonal
covariance shrinkage from the existing quant engine, checks linear feasibility before
SLSQP, reserves estimated cost in cash, and separately verifies turnover and cash.
Infeasible forced exits are errors, not relaxed constraints. No live integration.
The fixed shrinkage intensity is not the Ledoit–Wolf optimal estimator.

## NautilusTrader diagnostic

The legacy open/close replay now uses a cash account rather than a unit-leverage margin
account. Buy quantity is bounded by available cash including fees, with a price-capped IOC
order; sells cannot exceed holdings. This changes the simulation's timing and fill
assumptions, so it is not a next-open execution parity claim. The replay now requires recorded OHLCV and explicit close/availability timestamps
by default (`date,symbol,open,high,low,close,volume,close_at,available_at`).
Only the explicit `--legacy-open-close` fixture diagnostic assumes bar range and
volume, labeled in the result. Missing overlap in the
parity statistic returns null rather than a misleading perfect zero. Real OHLCV/quotes,
venue timestamps, settlement and observed fees/fills are needed for verified parity.
The existing API's open/close-only comparison is explicitly labeled as a diagnostic.

For observed execution calibration, supply licensed actual fill records with
`fill_id,asset_class,side,quantity,reference_price,filled_price,fee_usd,decision_at,filled_at,available_at`.
The reference must have been known and executable at the decision; use actual reported
fees rather than the existing execution report's modeled crypto fee. The command fits
per-asset/per-side p90 cost budgets on pre-cutoff available fills, and measures budget
exceedance on a later decision holdout known by the as-of timestamp. It requires at least
30 training fills and 10 holdout fills in each group, otherwise reports blocked data.

```sh
python -m app.jobs ai-calibrate-execution --input actual-fills.csv \
  --cutoff 2025-01-01T00:00:00Z --as-of 2026-01-01T00:00:00Z \
  --provenance 'audited execution export with actual fees'
```

Calibration is not adopted by the trading runtime or risk gates.

## Research references

- Feast, [point-in-time joins](https://docs.feast.dev/v0.39-branch/getting-started/concepts/point-in-time-joins):
  historical retrieval must respect the decision timestamp and relative TTL.
- Ledoit and Wolf, [Honey, I Shrunk the Sample Covariance Matrix](https://ledoit.net/honey.pdf),
  Journal of Portfolio Management (2004): covariance estimation error motivates shrinkage.
- NautilusTrader, [fill models](https://nautilustrader.io/docs/latest/concepts/backtesting/fill-models/):
  historical replay requires explicit simulated liquidity and fill assumptions.

FinRL's [research framework paper](https://arxiv.org/abs/2111.09395) motivates comparing
policies under consistent frictions and chronological evaluation.

No real historic dataset, delisting outcome feed, historical eligibility archive or
broker execution sample is bundled; fixture tests establish software behavior only.
