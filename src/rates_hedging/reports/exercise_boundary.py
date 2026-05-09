"""Exercise-boundary diagnostics for standard Bermudan reports."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from rates_hedging.reports.residual_analytics import boundary_diagnostics_frame


def exercise_region_label(boundary_distance: np.ndarray, *, boundary_epsilon: float = 1.0e-10) -> np.ndarray:
    """Label exercise, continuation, and near-boundary regions."""

    distance = np.asarray(boundary_distance, dtype=np.float64)
    labels = np.full(distance.shape, "near_boundary", dtype=object)
    labels[distance > float(boundary_epsilon)] = "continuation"
    labels[distance < -float(boundary_epsilon)] = "exercise"
    labels[~np.isfinite(distance)] = "unknown"
    return labels


def build_exercise_event_frame(
    *,
    time_idx: int,
    state,
    active_mask: np.ndarray,
    exercise_mask: np.ndarray,
    exercise_value: np.ndarray | None,
    continuation_value: np.ndarray | None,
    policy_target_settlement_value: np.ndarray,
    realized_target_settlement_value: np.ndarray,
    strategy_label: str,
    inner_model_label: str,
    outer_model_label: str,
    boundary_epsilon: float = 1.0e-10,
) -> pd.DataFrame:
    """Build one row per path for an exercise monitoring date."""

    n_paths = int(state.n_paths)
    exercise = (
        np.full(n_paths, np.nan, dtype=np.float64)
        if exercise_value is None
        else np.asarray(exercise_value, dtype=np.float64)
    )
    continuation = (
        np.full(n_paths, np.nan, dtype=np.float64)
        if continuation_value is None
        else np.asarray(continuation_value, dtype=np.float64)
    )
    boundary_distance = continuation - exercise
    return pd.DataFrame(
        {
            "path_id": state.path_indices,
            "time_idx": int(time_idx),
            "time": float(state.time),
            "strategy_label": strategy_label,
            "inner_model_label": inner_model_label,
            "outer_model_label": outer_model_label,
            "active": np.asarray(active_mask, dtype=bool),
            "exercise_indicator": np.asarray(exercise_mask, dtype=bool),
            "exercise_value": exercise,
            "continuation_value": continuation,
            "boundary_distance": boundary_distance,
            "exercise_region_label": exercise_region_label(boundary_distance, boundary_epsilon=boundary_epsilon),
            "policy_target_settlement_value": np.asarray(policy_target_settlement_value, dtype=np.float64),
            "realized_target_settlement_value": np.asarray(realized_target_settlement_value, dtype=np.float64),
        }
    )


def summarize_exercise_regions(frame: pd.DataFrame | None) -> pd.DataFrame | None:
    """Summarize exercise-region counts by monitor date."""

    if frame is None or frame.empty:
        return None
    rows: list[dict[str, Any]] = []
    group_cols = ["time_idx", "time", "exercise_region_label"]
    for keys, group in frame.groupby(group_cols, dropna=False):
        time_idx, time, region = keys
        rows.append(
            {
                "time_idx": int(time_idx),
                "time": float(time),
                "exercise_region_label": region,
                "path_count": int(group.shape[0]),
                "exercise_rate": float(group["exercise_indicator"].mean()),
                "boundary_distance_mean": float(group["boundary_distance"].mean()),
                "boundary_distance_abs_mean": float(group["boundary_distance"].abs().mean()),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "boundary_diagnostics_frame",
    "build_exercise_event_frame",
    "exercise_region_label",
    "summarize_exercise_regions",
]
