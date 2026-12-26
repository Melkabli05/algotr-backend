"""Opt-in AI research runs, deliberately disconnected from model promotion and order execution."""

import hashlib
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from app.core import audit, registry, sidecar

Model = Literal[
    "elastic-net",
    "lightgbm",
    "lightgbm-quantiles",
    "lambdamart",
    "catboost",
    "chronos-3-mini",
    "chronos-3-small",
    "chronos-3-tiny",
    "timesfm-2.5",
    "modernbert-events",
    "recurrent-ppo",
    "fixed-share",
]
MODELS: dict[str, str] = {
    "elastic-net": "Cross-sectional return regression baseline",
    "lightgbm": "Nonlinear cross-sectional return regression",
    "lightgbm-quantiles": "Cross-sectional downside/upside quantile regression",
    "lambdamart": "Cross-sectional learning-to-rank",
    "catboost": "Independent boosted-tree return regressor",
    "chronos-3-mini": "46M-parameter probabilistic forecast",
    "chronos-3-small": "156M-parameter probabilistic forecast",
    "chronos-3-tiny": "25M-parameter probabilistic forecast",
    "timesfm-2.5": "Independent quantile forecast",
    "modernbert-events": "Supervised financial event classification",
    "recurrent-ppo": "Recurrent long-only portfolio policy",
    "fixed-share": "Full-information online ensemble comparison",
}
PANEL_MODELS: tuple[Model, ...] = (
    "elastic-net",
    "lightgbm",
    "lightgbm-quantiles",
    "lambdamart",
    "catboost",
)
ARTIFACT_RELEASES = {
    "chronos-3-mini": date(2026, 12, 6),
    "chronos-3-small": date(2026, 12, 6),
    "chronos-3-tiny": date(2026, 12, 6),
    "timesfm-2.5": date(2025, 9, 15),
    "modernbert-events": date(2024, 12, 19),
}
ATTEMPT = "ai-challenger-attempt"
FINISHED = "ai-challenger-result"
RunJob = Callable[..., sidecar.JobResult]


class Config(BaseModel):
    model: Model
    since: date
    provenance: str = Field(min_length=10)
    seed: int = Field(default=1, ge=0)
    lookback_days: int = Field(default=1095, ge=100)
    embargo_days: int = Field(default=5, ge=1)
    horizon: Literal[1, 5, 21] = 5
    context: int = Field(default=256, ge=64, le=2048)
    model_path: Path | None = None
    artifact_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    artifact_revision: str | None = Field(default=None, pattern=r"^[a-f0-9]{40,64}$")
    artifact_cutoff: date | None = None
    cost_bps: float = Field(default=5, ge=0, le=1000)
    timesteps: int = Field(default=30000, ge=512, le=1000000)
    training_data_license: str | None = None

    @model_validator(mode="after")
    def check_artifact(self) -> "Config":
        release = ARTIFACT_RELEASES.get(self.model)
        if release is not None:
            if (
                self.model_path is None
                or self.artifact_sha256 is None
                or self.artifact_revision is None
                or self.artifact_cutoff is None
            ):
                raise ValueError("Pinned local artifact, SHA-256, revision and cutoff are required")
            if self.artifact_cutoff < release or self.since <= self.artifact_cutoff:
                raise ValueError(
                    "Evaluation must start after the declared cutoff and model release"
                )
        elif any(
            (self.model_path, self.artifact_sha256, self.artifact_revision, self.artifact_cutoff)
        ):
            raise ValueError("This candidate does not accept a pretrained artifact")
        if self.model == "modernbert-events" and not self.training_data_license:
            raise ValueError("Explicit training data license/provenance required")
        return self

    def task(self) -> str:
        if self.model.startswith("chronos-3-") or self.model == "timesfm-2.5":
            return "challenger_forecast"
        if self.model == "modernbert-events":
            return "challenger_events"
        if self.model == "recurrent-ppo":
            return "challenger_recurrent"
        if self.model == "fixed-share":
            return "challenger_ensemble"
        return "challenger_panel"


class Status(BaseModel):
    model: str
    description: str
    status: Literal["not_evaluated", "attempted", "evaluated", "blocked_data", "failed"]
    latest: dict[str, Any] | None = None
    trading_eligible: Literal[False] = False


def catalogue(log: audit.AuditStore) -> list[Status]:
    latest: dict[str, tuple[str, dict[str, Any]]] = {}
    for entry in log.entries():
        if entry.kind in (ATTEMPT, FINISHED):
            latest[entry.payload["model"]] = (entry.kind, entry.payload)
    found = []
    for model, description in MODELS.items():
        item = latest.get(model)
        status: Literal["not_evaluated", "attempted", "evaluated", "blocked_data", "failed"] = (
            "not_evaluated"
        )
        if item:
            if item[0] == ATTEMPT:
                status = "attempted"
            elif item[1]["status"] == "ok":
                status = "evaluated"
            elif "Blocked by data:" in (item[1].get("error") or ""):
                status = "blocked_data"
            else:
                status = "failed"
        found.append(
            Status(
                model=model,
                description=description,
                status=status,
                latest=item[1] if item else None,
            )
        )
    return found


def evaluate(
    config: Config,
    frame: pd.DataFrame,
    log: audit.AuditStore,
    run: RunJob = sidecar.run_job,
) -> sidecar.JobResult:
    """Record each attempt before inference. No comparison can confer trading eligibility."""
    params = config.model_dump(mode="json", exclude={"model_path"})
    if config.model_path is not None:
        path = config.model_path.resolve()
        if not path.is_dir() or registry.artifact_hash(str(path)) != config.artifact_sha256:
            raise ValueError("Local model artifact missing or SHA-256 mismatch")
        if not any(path.rglob("*.safetensors")):
            raise ValueError("Only local safetensors model weights are accepted")
        params["model_path"] = str(path)
    # File paths aren't identities. The data and model-weight fingerprints are.
    data_hash = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
    identity = {k: v for k, v in params.items() if k != "model_path"}
    trial_hash = audit.digest({"revision": 1, "config": identity, "data": data_hash})
    common = {
        "model": config.model,
        "trial_hash": trial_hash,
        "data_hash": data_hash,
        "config": identity,
        "trading_eligible": False,
    }
    log.record(ATTEMPT, common)
    try:
        if not sidecar.available() and run is sidecar.run_job:
            raise sidecar.SidecarUnavailableError("Install the research sidecar first")
        outcome = run(config.task(), params, {"data": frame}, timeout=7200)
    except Exception as exc:
        outcome = sidecar.JobResult(task=config.task(), status="error", seconds=0, error=str(exc))
    if outcome.status == "ok" and (
        outcome.data is None or outcome.data.get("trading_eligible") is not False
    ):
        outcome = sidecar.JobResult(
            task=config.task(),
            status="error",
            seconds=outcome.seconds,
            error="Research-only result contract violated",
        )
    log.record(
        FINISHED,
        {
            **common,
            "status": outcome.status,
            "error": outcome.error,
            "metrics": outcome.data.get("metrics", {}) if outcome.data else {},
            "result_hash": audit.digest(outcome.data) if outcome.data else None,
            "seconds": outcome.seconds,
        },
    )
    return outcome


def benchmark_panel(
    config: Config,
    frame: pd.DataFrame,
    log: audit.AuditStore,
    run: RunJob = sidecar.run_job,
) -> dict[str, sidecar.JobResult]:
    """Run all tabular challengers on one immutable panel and fold configuration.

    Every candidate gets its own audited attempt/result, including failures. This does
    not choose a winner, register a production model, or alter the independent gates.
    """
    if config.model not in PANEL_MODELS:
        raise ValueError("Benchmark requires a tabular challenger configuration")
    return {
        model: evaluate(config.model_copy(update={"model": model}), frame, log, run)
        for model in PANEL_MODELS
    }


class BenchmarkGroup(BaseModel):
    comparison_id: str
    data_hash: str
    configuration: dict[str, Any]
    results: list[Status]
    matched_samples: bool = False
    trading_eligible: Literal[False] = False


def comparisons(log: audit.AuditStore) -> list[BenchmarkGroup]:
    """Group recorded panel evaluations by identical data and non-model configuration."""
    groups: dict[str, BenchmarkGroup] = {}
    for entry in log.entries():
        if entry.kind not in (ATTEMPT, FINISHED):
            continue
        payload = entry.payload
        model = payload.get("model")
        if model not in PANEL_MODELS:
            continue
        configuration = {k: v for k, v in payload["config"].items() if k != "model"}
        data_hash = payload["data_hash"]
        key = audit.digest({"data": data_hash, "config": configuration})
        group = groups.setdefault(
            key,
            BenchmarkGroup(
                comparison_id=key, data_hash=data_hash, configuration=configuration, results=[]
            ),
        )
        state: Literal["attempted", "evaluated", "blocked_data", "failed"] = "attempted"
        if entry.kind == FINISHED:
            state = (
                "evaluated"
                if payload["status"] == "ok"
                else (
                    "blocked_data"
                    if "Blocked by data:" in (payload.get("error") or "")
                    else "failed"
                )
            )
        group.results = [r for r in group.results if r.model != model]
        group.results.append(
            Status(model=model, description=MODELS[model], status=state, latest=payload)
        )
    for group in groups.values():
        evaluated = [r for r in group.results if r.status == "evaluated"]
        hashes = [
            (r.latest or {}).get("metrics", {}).get("scored_sample_sha256") for r in evaluated
        ]
        group.matched_samples = (
            len(hashes) >= 2
            and all(isinstance(h, str) and len(h) == 64 for h in hashes)
            and len(set(hashes)) == 1
        )
    return list(reversed(list(groups.values())))
