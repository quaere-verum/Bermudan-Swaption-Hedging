from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from rates_hedging.core.artifacts import OuterSimulationArtifacts, make_config_hash
from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.instruments.bermudan import BermudanSwaption


def shared_artifact_hash(payload: Mapping[str, Any]) -> str:
    """Hash JSON-serializable artifact identity metadata."""

    return make_config_hash(payload)


@dataclass(frozen=True)
class TargetPremiumArtifact:
    values: np.ndarray
    metadata: dict[str, Any]

    def validate(
        self,
        *,
        n_paths: int,
        target_hash: str | None = None,
        inner_model_hash: str | None = None,
        outer_artifact_hash: str | None = None,
    ) -> None:
        if self.values.shape != (n_paths,):
            raise ValueError(f"Premium artifact has shape {self.values.shape}, expected {(n_paths,)}.")
        _validate_optional_hash(self.metadata, "target_hash", target_hash)
        _validate_optional_hash(self.metadata, "inner_model_hash", inner_model_hash)
        _validate_optional_hash(self.metadata, "outer_artifact_hash", outer_artifact_hash)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "target_premium.npy", self.values)
        (directory / "target_premium_metadata.json").write_text(
            json.dumps(self.metadata, indent=2, sort_keys=True),
            encoding="utf-8",
        )


@dataclass(frozen=True)
class ExercisePolicyArtifact:
    table: pd.DataFrame
    metadata: dict[str, Any]

    def validate(
        self,
        *,
        n_paths: int,
        times: np.ndarray,
        target_hash: str | None = None,
        inner_model_hash: str | None = None,
        outer_artifact_hash: str | None = None,
    ) -> None:
        required = {
            "path_id",
            "time_idx",
            "time",
            "exercise_value",
            "continuation_value",
            "exercise",
            "target_settlement_value",
        }
        missing = required.difference(self.table.columns)
        if missing:
            raise ValueError(f"Exercise policy artifact is missing columns: {sorted(missing)}.")
        max_path = int(self.table["path_id"].max()) if not self.table.empty else -1
        if max_path >= n_paths:
            raise ValueError(f"Exercise policy path_id {max_path} exceeds n_paths={n_paths}.")
        time_indices = self.table["time_idx"].to_numpy(dtype=np.int64)
        if np.any(time_indices < 0) or np.any(time_indices >= times.shape[0]):
            raise ValueError("Exercise policy contains time_idx outside the outer artifact grid.")
        policy_times = self.table["time"].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(policy_times, times[time_indices], rtol=0.0, atol=1.0e-12)
        _validate_optional_hash(self.metadata, "target_hash", target_hash)
        _validate_optional_hash(self.metadata, "inner_model_hash", inner_model_hash)
        _validate_optional_hash(self.metadata, "outer_artifact_hash", outer_artifact_hash)

    def event_for_time_idx(
        self,
        time_idx: int,
        *,
        n_paths: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = self.table[self.table["time_idx"].to_numpy(dtype=np.int64) == int(time_idx)]
        if rows.empty:
            return (
                np.zeros(n_paths, dtype=bool),
                np.zeros(n_paths, dtype=np.float64),
                np.zeros(n_paths, dtype=np.float64),
            )
        exercise = np.zeros(n_paths, dtype=bool)
        settlement = np.zeros(n_paths, dtype=np.float64)
        continuation = np.zeros(n_paths, dtype=np.float64)
        path_ids = rows["path_id"].to_numpy(dtype=np.int64)
        exercise[path_ids] = rows["exercise"].to_numpy(dtype=bool)
        settlement[path_ids] = rows["target_settlement_value"].to_numpy(dtype=np.float64)
        continuation[path_ids] = rows["continuation_value"].to_numpy(dtype=np.float64)
        return exercise, settlement, continuation

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.table.to_parquet(directory / "exercise_policy.parquet", index=False, engine="pyarrow")
        (directory / "exercise_policy_metadata.json").write_text(
            json.dumps(self.metadata, indent=2, sort_keys=True),
            encoding="utf-8",
        )


def _validate_optional_hash(metadata: Mapping[str, Any], key: str, expected: str | None) -> None:
    if expected is None:
        return
    actual = metadata.get(key)
    if actual != expected:
        raise ValueError(f"Artifact {key}={actual!r}, expected {expected!r}.")


def load_target_premium_artifact(directory: Path) -> TargetPremiumArtifact:
    return TargetPremiumArtifact(
        values=np.asarray(np.load(directory / "target_premium.npy"), dtype=np.float64),
        metadata=json.loads((directory / "target_premium_metadata.json").read_text(encoding="utf-8")),
    )


def load_exercise_policy_artifact(directory: Path) -> ExercisePolicyArtifact:
    return ExercisePolicyArtifact(
        table=pd.read_parquet(directory / "exercise_policy.parquet"),
        metadata=json.loads((directory / "exercise_policy_metadata.json").read_text(encoding="utf-8")),
    )


def build_target_premium_artifact(
    *,
    target,
    state: MarketStateBatch,
    inner_model,
    metadata: Mapping[str, Any],
) -> TargetPremiumArtifact:
    values = np.asarray(inner_model.value_batch(target, state.time, state), dtype=np.float64)
    return TargetPremiumArtifact(values=values, metadata=dict(metadata))


def build_hw_tree_exercise_policy_artifact(
    *,
    target: BermudanSwaption,
    outer_artifacts: OuterSimulationArtifacts,
    inner_model,
    metadata: Mapping[str, Any],
) -> ExercisePolicyArtifact:
    rows: list[pd.DataFrame] = []
    for exercise_time in target.exercise_times:
        matches = np.where(np.isclose(outer_artifacts.times, exercise_time, atol=1.0e-10))[0]
        if matches.size != 1:
            raise ValueError(f"Exercise time {exercise_time} is not represented exactly in outer artifact times.")
        time_idx = int(matches[0])
        state = outer_artifacts.state_batch(time_idx)
        exercise_value = target.immediate_exercise_value_batch(state.time, state, inner_model)
        future_exercise_times = target.exercise_times[target.exercise_times > state.time + 1.0e-12]
        if future_exercise_times.size == 0:
            continuation = np.zeros(state.n_paths, dtype=np.float64)
        else:
            remaining = BermudanSwaption(
                instrument_id=f"{target.instrument_id}_remaining_after_{state.time:g}",
                exercise_times=future_exercise_times,
                underlying_swap=target.underlying_swap,
                option_type=target.option_type,
            )
            continuation = np.asarray(inner_model.value_batch(remaining, state.time, state), dtype=np.float64)
        exercise = exercise_value >= continuation
        rows.append(
            pd.DataFrame(
                {
                    "path_id": state.path_indices,
                    "time_idx": time_idx,
                    "time": state.time,
                    "exercise_value": exercise_value,
                    "continuation_value": continuation,
                    "exercise": exercise,
                    "target_settlement_value": np.where(exercise, np.maximum(exercise_value, 0.0), 0.0),
                }
            )
        )
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return ExercisePolicyArtifact(table=table, metadata=dict(metadata))
