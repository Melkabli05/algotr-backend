# Autonomous operations evidence

## Promotion and research eligibility

PPO, SAC and A2C remain the existing agent desk. The registry promotes a challenger only after at least 30 uniquely matched, finite, post-training shadow returns and a strictly positive Sharpe exceeding its champion, with matching feature version and intact weights/scaler hashes. The same transaction persists the evidence and swaps the registry champion; a registry error does not switch the local champion. This retains the existing 30-session screening policy rather than claiming statistical significance or future alpha. A bootstrapped initial champion is for comparison only: the registered ensemble is ineligible to supply trading signals until all of its agents have forward promotion evidence as well as the existing ensemble lab gate. Unverified manual RL promotion is refused. Research-only tabular, foundation-model and language-model challengers stay research-only; there is no production adapter or authorization for those candidates.

The existing independent pre-trade risk and Shariah checks, broker and node gates, and long-only cash constraints remain mandatory. No live or paper configuration is enabled by these changes.

## Traceability

- Target writes receive a durable batch UUID. PostgreSQL serializes replacement against the arbiter snapshot; the corresponding arbitration record stores that ID and the command ID. Legacy rows have null IDs and are not guessed from timestamps.
- `GET /systematic/execution-trace?batch=<uuid>` returns persisted arbitration decisions, their command/status events, primary and linked child orders, and recorded fills. A batch describes a net portfolio decision; it does not allocate the net fill between its contributing strategies.
- In the UI, a persisted authorized advisory buy can be opened in the manual direct order ticket. An optional explicit `decision_id` in `/orders` is checked against the stored decision and symbol and recorded as a foreign key. Order authorization still comes from the independent checks. Preview decisions, unsupported routes, and symbol-matched orders are not assigned a link. `GET /intelligence/decisions/{decision_id}/trace` returns the actual linked commands, never inferred matches.
- The two Alembic migrations add nullable, indexed IDs for backwards compatibility and a foreign key for explicit decision links. Apply migrations before updating API and node binaries.

## Readiness

`GET /systematic/readiness` consolidates time-stamped observations of automation configuration, broker/cash/holdings, node heartbeat, breakers, model drift/registry, strategy stages, completed daily-bar quality, recorded AAOIFI verdicts, reconciliation and audit integrity. Unknown or missing evidence remains unknown. This is an informational report, not a trading permission: `authorization_verified` is always false. Do not treat an empty audit log, healthy heartbeat or production model registration as trading authorization.

## Verification

The database integration tests use isolated PostgreSQL and synthetic fixtures; no test result is a financial result. The frontend alignment branch generates OpenAPI against the matching backend PR, while frontend main checks backend main. The frontend CI browser smoke uses a disposable database, dummy broker account, scheduler-disabled backend, real HTTP requests and Chromium. Other external services are deliberately unavailable in this smoke; it does not verify external market-data entitlements or paper/live venue execution.

Real promotion/benchmark outcomes still require licensed and point-in-time market/event coverage and observed forward shadow sessions. Nothing in this change creates or substitutes such evidence.
