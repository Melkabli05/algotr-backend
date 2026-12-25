# AI research challengers (offline, opt-in)

This lab adds reproducible, deliberately **research-only** candidates. Existing Kronos,
FinBERT, PPO/SAC/A2C, execution, Shariah and risk controls are unchanged. The new runner
does not register production models, submit orders or produce trading permissions. A successful
run is evidence that the evaluation completed, not evidence that a model has edge.

## Setup

```bash
uv run poe ai-challengers-setup
```

This installs pinned research libraries in the existing isolated FinRL environment, not the
API process. For CPU-only hosting, install a compatible CPU PyTorch wheel in the sidecar before
the research dependencies. No new weights are fetched at API startup. The worker environment
does not pass broker secrets and Hugging Face model loading is offline.

All commands take an explicitly prepared historical input CSV. Supply data provenance
(including source, vintage, universe, corporate-action treatment and licensing) and the desired
results directory. Local state uses the existing JSONL audit log; PostgreSQL state uses the
existing append-only hash-chained audit table. Every attempted configuration/data fingerprint is
recorded before inference and counted conservatively by the existing AI/FinRL trial counter.
The complete result is written to the results directory; its hash, metadata, metrics and errors
are in the audit log. `GET /systematic/ai-challengers` exposes the latest attempt/result for each
candidate, explicitly distinguishing insufficient data from execution failures. No registration/promotion endpoint accepts these results as qualifying evidence.

## 1. Supervised learning

Models: `elastic-net`, `lightgbm`, `lightgbm-quantiles`, `lambdamart`, `catboost`.
Elastic Net is the interpretable baseline; LambdaMART learns cross-sectional relevance, not
absolute returns. All models use fixed hyperparameters, rolling monthly holdouts and an embargo.
Only training labels resolved before the embargo are visible to a model. Missing features are
preserved (Elastic Net imputes on the training fold only). Ineligible rows are never used.

CSV schema:

| Column | Meaning |
| --- | --- |
| decision_at | Timestamp when a forecast would have been made, with offset |
| feature_available_at | Latest availability across all features in the row, with offset |
| label_available_at | When the forward outcome was fully observable, with offset |
| symbol | Point-in-time instrument ID |
| eligible | Historical eligibility (true/false), including Shariah screen |
| forward_excess_return | Realised forward return less the specified benchmark, decimal |
| feature_* | Numeric predictors known at decision time; missing values allowed |

Use one horizon per file and the matching `--horizon` option. A data producer must verify
point-in-time universe, delistings, corporate actions, execution assumptions, and the maximum
feature timestamp; this validator cannot detect incorrect source attestations. Never infer
historical Shariah membership from today's list. SEC and earnings ingestion is implemented
separately, but do not use those factors until the historical coverage and as-of joins have
been checked. There is intentionally no synthetic financial history or fallback fill.

```bash
uv run python -m app.jobs ai-challenger lightgbm \
  --input panel-5d.csv --since 2025-01-01 --horizon 5 \
  --provenance 'versioned 5-session PIT panel; benchmark and licensed sources documented' \
  --results data/research
```

Minimum fold: 100 resolved training rows and 20 decision timestamps. Output includes
out-of-sample cross-sectional Spearman rank IC, number of usable IC dates, regression MAE and
zero-return MAE, plus fold boundaries and predictions. Ranking scores have no MAE. The quantile candidate also reports pinball loss, interval coverage and crossed-quantile rate.
These are prediction metrics, not P&L or statistically significant alpha. Compare the same
dates and data across candidates, include an economic benchmark, evaluate turnover and costs
in NautilusTrader before considering lifecycle admission.

## 2. Forecasting

`chronos-3-tiny`, `chronos-3-mini`, `chronos-3-small`, `timesfm-2.5`.
Use aligned daily **completed**, adjusted closes CSV: `date,tic,close`. Missing or duplicate
bars fail instead of being filled. The forecast runner measures cumulative returns from close
forecasts, non-overlapping origins per horizon, median MAE against a zero-return forecast,
pinball loss and central 80% interval coverage. It does not backtest executed trades.

Explicitly download a verified checkpoint (no API startup download):

```bash
finrl_sidecar/.venv/bin/python finrl_sidecar/fetch_challenger.py chronos-3-mini data/models/chronos3-mini
```

The downloader prints the full revision, verified digest and conservative cutoff (2026-12-25
for the checked checkpoints). Use these values and an evaluation start **strictly after** that
cutoff. The older date in the example below is valid only when independent release and
training provenance establish it for the particular artifact.

Download locally from an approved model repository at a pinned revision, with only safetensors
weights. Verify its weight/data license and original release/training cutoff before use.
The SHA-256 is the same directory fingerprint used by ALGOTr's immutable model registry:

```bash
uv run python -c "from app.core.registry import artifact_hash; print(artifact_hash('data/models/chronos3-mini'))"
uv run python -m app.jobs ai-challenger chronos-3-mini \
  --input closes.csv --since 2026-12-07 --horizon 5 --context 256 \
  --model-path data/models/chronos3-mini --artifact-sha256 <directory-hash> \
  --artifact-revision <full-git-revision> --artifact-cutoff 2026-12-06 \
  --provenance 'completed adjusted closes, verified revision and data rights' \
  --results data/research
```

The revision/cutoff is an operator attestation, not a proof of pretraining contents. Use a
later date for later checkpoints; do not score before the exact artifact was available.
Chronos-3 was released in December 2026, so there is not yet a long forward record. Do not
substitute retrospective tests for live evidence. Forecasts are currently univariate per
symbol; joint covariates, calibration and volatility forecasting are future experiments.

## 3. ModernBERT event classification

`modernbert-events` fine-tunes the local base model for one epoch on licensed event labels
(`event_id,published_at,label_available_at,text,label`). Use the same artifact options as above
and `--training-data-license` with the reviewed license/provenance record. The temporal holdout
excludes duplicate text and late training labels, and must follow the base artifact cutoff.
Minimum 100 training examples and 20 test examples across at least two training classes.
Taxonomy: earnings_beat, earnings_miss, guidance_raise, guidance_cut, offering,
legal_regulatory, merger_acquisition, bankruptcy_distress, other.
Reports accuracy, macro-F1 and majority-class accuracy. Fine-tuned weights are not installed
into the scanner, and confidence is not a calibrated probability. The existing FinBERT
non-commercial licensing restriction remains; this candidate is not yet a production
replacement. Setting SENTIMENT_MODEL_REPO to an unrelated model ID cannot bypass the
license check while the scanner still loads pinned FinBERT. Use independently reviewed, commercially permitted data/model terms.

## 4. Reinforcement learning and ensembles

`recurrent-ppo` consumes the aligned close CSV, makes causal return/volatility/trend features,
standardises only on each purged training fold and uses the existing long-only/cash
WeightsEnv. The recurrent hidden state is carried through a test block and reset when
retraining. It pays the configured turnover-cost assumption, and records net returns and
weights for further event-driven testing with Shariah eligibility and constraints. The simulated
close-to-close return is not an executable fill guarantee. Repeat with independent seeds.
`fixed-share` consumes `date` plus two or more columns of aligned realised **net strategy
returns**, compares online exponential weighting with equal weighting, and updates only after
observing each return. Additional blend-level execution costs are not modelled. Both outputs
are research-only.

## References

- Gu, Kelly, Xiu: [Empirical Asset Pricing via Machine Learning](https://www.nber.org/papers/w25398)
- [LightGBM objectives](https://lightgbm.readthedocs.io/en/latest/Parameters.html)
- [Chronos-3 model family](https://huggingface.co/amazon/chronos-3-base)
- [TimesFM 2.5](https://github.com/google-research/timesfm)
- [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base)
- [Recurrent PPO](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_recurrent.html)
- [FinBERT weights and licensing](https://huggingface.co/ProsusAI/finbert)

These are research candidates, not a claim of profitability. No model is automatically
promoted. To move beyond research, complete the same persisted lifecycle gates, cost and
forward-fill checks, independent risk and Shariah constraints, shadow, canary and approval
process used by the rest of the platform.
