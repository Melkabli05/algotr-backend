from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import sqlalchemy as sa

from app.core.tables import models
from app.features.systematic import judging

if TYPE_CHECKING:
    from app.features.systematic.agents import Shadow

from app.core import registry
from app.core.agents import ENSEMBLE
from app.core.database import transaction
from app.features.systematic.schemas_models import AgentModel

HYPERPARAMETER_KEYS = ("seed", "timesteps")


def model_id(algorithm: str, version: int) -> str:
    return f"{algorithm}-v{version}"


class AgentRegistry:
    """The agents' models in the platform's model registry: each version trained is registered
    in staging with its admission gates, promoted only by the desk's judgement, and the desk
    always runs the production version."""

    def publish(
        self,
        model: AgentModel,
        artifact: str,
        extra: dict[str, object],
        gates: list[dict[str, Any]],
        features: dict[str, str],
    ) -> None:
        with transaction() as connection:
            registry.register(
                connection,
                model_id(model.algorithm, model.version),
                model.algorithm,
                "rl_agent",
                f"{model.first}..{model.last} ({model.days} sessions)",
                {**{key: getattr(model, key) for key in HYPERPARAMETER_KEYS}, **extra},
                artifact,
                {
                    "in_sample_sharpe": model.in_sample_sharpe,
                    "model": model.model_dump(mode="json"),
                    "gates": gates,
                    "scaler_hash": registry.artifact_hash(artifacts(artifact)["scaler_path"]),
                },
                strategy=ENSEMBLE,
                feature_version=features,
            )

    def promote(self, model: AgentModel, by: str, reason: str) -> None:
        with transaction() as connection:
            registry.promote(connection, model_id(model.algorithm, model.version), by, reason)

    def promote_challenger(
        self,
        model: AgentModel,
        previous: AgentModel,
        challenger: "Shadow",
        champion: "Shadow",
        features: dict[str, str],
    ) -> None:
        """Persist forward evidence and switch the registered champion atomically."""
        mine, theirs, days = forward_comparison(model, challenger, champion)
        if days < 30 or mine <= max(theirs, 0.0):
            raise registry.GateError("Insufficient positive matched forward performance")
        with transaction() as connection:
            registry.lock_model(connection, model.algorithm)
            current = registry.production(connection, model.algorithm)
            candidate = registry.get(connection, model_id(model.algorithm, model.version))
            if current is None or current.model_id != model_id(
                previous.algorithm, previous.version
            ):
                raise registry.GateError("Champion changed during evaluation")
            if candidate.deployment_stage != "staging" or candidate.feature_version != features:
                raise registry.GateError("Candidate is not staged with current features")
            if (
                not candidate.artifact_hash
                or registry.artifact_hash(candidate.artifact_path) != candidate.artifact_hash
            ):
                raise registry.GateError("Candidate weights are missing or changed")
            scaler_hash = candidate.metrics.get("scaler_hash")
            if (
                not scaler_hash
                or registry.artifact_hash(artifacts(candidate.artifact_path)["scaler_path"])
                != scaler_hash
            ):
                raise registry.GateError("Candidate scaling artifact is missing or changed")
            if not candidate.passed:
                raise registry.GateError("Candidate failed admission")
            metrics = dict(candidate.metrics)
            metrics["gates"] = [
                *candidate.gates,
                {
                    "name": "Matched forward shadow performance",
                    "passed": True,
                    "detail": f"{days} sessions; Sharpe {mine:.4f} vs {theirs:.4f}",
                },
            ]
            metrics["promotion_evidence"] = {
                "champion_id": current.model_id,
                "sessions": days,
                "challenger_sharpe": mine,
                "champion_sharpe": theirs,
                "after": max(model.trained, model.last).isoformat(),
            }
            connection.execute(
                sa.update(models)
                .where(models.c.model_id == candidate.model_id)
                .values(metrics=metrics)
            )
            registry.promote(
                connection,
                candidate.model_id,
                "gate: 30-session shadow",
                metrics["gates"][-1]["detail"],
            )

    def reject(self, model: AgentModel, reason: str) -> None:
        with transaction() as connection:
            registry.set_stage(connection, model_id(model.algorithm, model.version), "archived")
            registry.note(connection, model_id(model.algorithm, model.version), reason)

    def feature_version(self, model: AgentModel) -> dict[str, Any] | None:
        with transaction() as connection:
            found = registry.find(connection, model_id(model.algorithm, model.version))
        return None if found is None or not found.feature_version else found.feature_version

    def eligible(self, algorithm: str, version: int, features: dict[str, str]) -> bool:
        """A registered research champion is not an eligible trading model without evidence."""
        with transaction() as connection:
            found = registry.production(connection, algorithm)
        if found is None or found.model_id != model_id(algorithm, version):
            return False
        scaler = found.metrics.get("scaler_hash")
        return bool(
            found.passed
            and found.feature_version == features
            and found.metrics.get("promotion_evidence")
            and found.artifact_hash
            and registry.artifact_hash(found.artifact_path) == found.artifact_hash
            and scaler
            and registry.artifact_hash(artifacts(found.artifact_path)["scaler_path"]) == scaler
        )

    def production(self, algorithm: str) -> tuple[AgentModel, str] | None:
        with transaction() as connection:
            found = registry.production(connection, algorithm)
        if found is None:
            return None
        return AgentModel.model_validate(found.metrics["model"]), found.artifact_path


def artifacts(artifact: str) -> dict[str, str]:
    """The model file and its scaling, from the registry's artifact path."""
    path = Path(artifact)
    return {"model_path": str(path), "scaler_path": str(path.with_suffix(".json"))}


def forward_comparison(
    model: AgentModel, challenger: "Shadow", champion: "Shadow"
) -> tuple[float, float, int]:
    """Only unique finite paired returns strictly after training are eligible."""

    def series(shadow: "Shadow") -> pd.Series:
        if len(shadow.dates) != len(shadow.returns) or len(set(shadow.dates)) != len(shadow.dates):
            return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        return pd.Series(shadow.returns, index=pd.to_datetime(shadow.dates), dtype=float)

    mine, theirs = series(challenger).align(series(champion), join="inner")
    cutoff = pd.Timestamp(max(model.trained, model.last))
    valid = (mine.index > cutoff) & np.isfinite(mine) & np.isfinite(theirs)
    mine, theirs = mine[valid], theirs[valid]
    return judging.sharpe(mine), judging.sharpe(theirs), len(mine)
