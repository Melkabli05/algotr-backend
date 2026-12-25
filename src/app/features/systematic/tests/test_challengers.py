from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from app.core import audit, registry, sidecar
from app.features.systematic import challengers, finrl_lab


def config(**kwargs: Any) -> challengers.Config:
    return challengers.Config.model_validate(
        {
            "model": "elastic-net",
            "since": "2025-03-01",
            "provenance": "synthetic test fixture",
            **kwargs,
        }
    )


def test_trial_and_result_are_recorded_and_counted(tmp_path: Path) -> None:
    log = audit.AuditLog(tmp_path / "audit.jsonl")

    def run(
        task: str, params: dict[str, Any], data: dict[str, pd.DataFrame], timeout: float
    ) -> sidecar.JobResult:
        assert task == "challenger_panel" and timeout == 7200
        assert log.entries()[0].kind == challengers.ATTEMPT
        return sidecar.JobResult(
            task=task,
            status="ok",
            seconds=1,
            data={"trading_eligible": False, "metrics": {"rows": 100}},
        )

    for _ in range(2):
        result = challengers.evaluate(config(), pd.DataFrame({"a": [1]}), log, run)
        assert result.status == "ok"
    assert finrl_lab.known_trials(log, []) == 1
    assert log.verify().valid
    found = challengers.catalogue(log)[0]
    assert found.status == "evaluated" and found.trading_eligible is False
    assert found.latest and found.latest["metrics"]["rows"] == 100


def test_reject_result_that_claims_trading_permission(tmp_path: Path) -> None:
    log = audit.AuditLog(tmp_path / "audit.jsonl")

    def run(*args: Any, **kwargs: Any) -> sidecar.JobResult:
        return sidecar.JobResult(
            task="challenger_panel", status="ok", seconds=1, data={"trading_eligible": True}
        )

    outcome = challengers.evaluate(config(), pd.DataFrame({"a": [1]}), log, run)
    assert outcome.status == "error"
    assert challengers.catalogue(log)[0].status == "failed"


def test_failed_sidecar_attempt_is_recorded(tmp_path: Path) -> None:
    log = audit.AuditLog(tmp_path / "audit.jsonl")

    def run(*args: Any, **kwargs: Any) -> sidecar.JobResult:
        raise RuntimeError("offline")

    assert challengers.evaluate(config(), pd.DataFrame({"a": [1]}), log, run).status == "error"
    assert finrl_lab.known_trials(log, []) == 1


def test_pretrained_cutoff_and_hash_are_mandatory(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="Pinned local artifact"):
        config(model="chronos-3-mini")
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"synthetic stand-in, not model weights")
    fields = {
        "model": "chronos-3-mini",
        "model_path": model,
        "artifact_sha256": registry.artifact_hash(str(model)),
        "artifact_revision": "a" * 40,
        "artifact_cutoff": date(2026, 12, 6),
    }
    with pytest.raises(ValidationError, match="after the declared cutoff"):
        config(**fields)
    valid = config(**fields, since="2026-12-07")
    (model / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        challengers.evaluate(valid, pd.DataFrame({"a": [1]}), audit.AuditLog(tmp_path / "log"))


def test_suite_audits_all_models_without_promoting(tmp_path: Path) -> None:
    log = audit.AuditLog(tmp_path / "audit.jsonl")

    def run(
        task: str, params: dict[str, Any], data: dict[str, pd.DataFrame], timeout: float
    ) -> sidecar.JobResult:
        assert task == "challenger_panel"
        if params["model"] == "catboost":
            return sidecar.JobResult(
                task=task, status="error", seconds=1, error="Blocked by data: test fixture"
            )
        return sidecar.JobResult(
            task=task, status="ok", seconds=1, data={"trading_eligible": False}
        )

    results = challengers.benchmark_panel(config(), pd.DataFrame({"a": [1]}), log, run)
    assert set(results) == set(challengers.PANEL_MODELS)
    assert results["catboost"].status == "error"
    assert len(log.entries()) == 2 * len(results)
    assert len({item.payload["data_hash"] for item in log.entries()}) == 1
    assert finrl_lab.known_trials(log, []) == len(results)
    assert all(not status.trading_eligible for status in challengers.catalogue(log))
    assert log.verify().valid


def test_comparisons_separate_datasets(tmp_path: Path) -> None:
    log = audit.AuditLog(tmp_path / "comparisons.jsonl")
    for dataset in ("first", "second"):
        for model in ("elastic-net", "lightgbm"):
            log.record(
                challengers.FINISHED,
                {
                    "model": model,
                    "data_hash": dataset,
                    "config": {"model": model, "seed": 1},
                    "status": "ok",
                    "metrics": {"rank_ic": 0.1},
                },
            )
    groups = challengers.comparisons(log)
    assert len(groups) == 2
    assert all(len(group.results) == 2 and not group.trading_eligible for group in groups)
