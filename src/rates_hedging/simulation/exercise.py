"""Exercise schedule and event helpers for the simulation loop."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from rates_hedging.hedges.interfaces import StrategyMonitorEvent
from rates_hedging.reports.exercise_boundary import build_exercise_event_frame


def settlement_index(times: np.ndarray, settlement_time: float) -> int:
    """Return the grid index for target settlement or raise a clear error."""

    matches = np.where(np.isclose(times, settlement_time, atol=1.0e-10))[0]
    if matches.size == 0:
        raise ValueError(f"Settlement time {settlement_time} is not on the outer time grid.")
    return int(matches[0])


def schedule_mask(times: np.ndarray, config: Mapping[str, Any], end_idx: int) -> np.ndarray:
    """Build the rebalance schedule mask from a strategy config."""

    mask = np.zeros(times.shape[0], dtype=bool)
    mode = config.get("rebalance_frequency", "every_time")
    if mode == "every_time":
        mask[1 : end_idx + 1] = True
        return mask

    year_steps = {
        "monthly": 1.0 / 12.0,
        "quarterly": 0.25,
        "semiannual": 0.5,
        "annual": 1.0,
    }
    if isinstance(mode, (int, float)):
        target_times = np.arange(times[0], times[end_idx] + 1.0e-12, float(mode))
    else:
        step = year_steps.get(str(mode))
        if step is None:
            raise ValueError(f"Unsupported rebalance frequency: {mode!r}")
        target_times = np.arange(times[0], times[end_idx] + 1.0e-12, step)
    for target_time in target_times[1:]:
        matches = np.where(np.isclose(times, target_time, atol=1.0e-10))[0]
        if matches.size:
            mask[int(matches[0])] = True
    return mask


def train_schedule_mask(times: np.ndarray, config: Mapping[str, Any], end_idx: int) -> np.ndarray:
    """Build the strategy retraining schedule mask."""

    mask = np.zeros(times.shape[0], dtype=bool)
    retrain_times = config.get("retrain_times", [])
    for retrain_time in retrain_times:
        matches = np.where(np.isclose(times, float(retrain_time), atol=1.0e-10))[0]
        if matches.size and int(matches[0]) <= end_idx:
            mask[int(matches[0])] = True
    return mask


def exercise_index_map(times: np.ndarray, exercise_times: np.ndarray) -> dict[int, int]:
    """Map outer time-grid indices to Bermudan exercise step indices."""

    mapping: dict[int, int] = {}
    for step_index, exercise_time in enumerate(exercise_times):
        matches = np.where(np.isclose(times, float(exercise_time), atol=1.0e-10))[0]
        if matches.size == 0:
            raise ValueError(f"Exercise time {exercise_time} is not on the outer time grid.")
        mapping[int(matches[0])] = int(step_index)
    return mapping


def resolve_exercise_event(
    *,
    time_idx: int,
    target,
    state,
    strategy,
    inner_model,
    realized_pricing_model,
    active_mask: np.ndarray,
    exercise_policy,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, object]:
    """Resolve policy exercise, policy settlement, and realized target settlement."""

    if exercise_policy is not None:
        policy_exercise, policy_settlement, policy_continuation = exercise_policy.event_for_time_idx(
            time_idx,
            n_paths=state.n_paths,
        )
        exercise_mask = active_mask & policy_exercise
        policy_target_settlement_event = np.where(exercise_mask, policy_settlement, 0.0)
        realized_settlement = target.settlement_value_batch(state.time, state, realized_pricing_model)
        target_settlement_event = np.where(exercise_mask, realized_settlement, 0.0)
        exercise_value = _exercise_policy_values(exercise_policy, time_idx, state.n_paths, "exercise_value")
        return (
            exercise_mask,
            policy_target_settlement_event,
            target_settlement_event,
            build_exercise_event_frame(
                time_idx=time_idx,
                state=state,
                active_mask=active_mask,
                exercise_mask=exercise_mask,
                exercise_value=exercise_value,
                continuation_value=policy_continuation,
                policy_target_settlement_value=policy_target_settlement_event,
                realized_target_settlement_value=target_settlement_event,
                strategy_label=strategy.name,
                inner_model_label=getattr(inner_model, "name", type(inner_model).__name__),
                outer_model_label=str(getattr(state, "model_name", None) or "outer_model"),
            ),
        )

    event = strategy.monitor_event_batch(
        time_idx=time_idx,
        target=target,
        state=state,
        inner_model=inner_model,
        active_mask=active_mask,
    )
    if event is None:
        raise ValueError("Bermudan benchmark requires a strategy monitor event at exercise dates.")
    realized_settlement = target.settlement_value_batch(state.time, state, realized_pricing_model)
    target_settlement_event = np.where(event.exercise_mask, realized_settlement, 0.0)
    return (
        event.exercise_mask,
        event.target_settlement_value,
        target_settlement_event,
        build_exercise_event_frame(
            time_idx=time_idx,
            state=state,
            active_mask=active_mask,
            exercise_mask=event.exercise_mask,
            exercise_value=event.exercise_value,
            continuation_value=event.continuation_value,
            policy_target_settlement_value=event.target_settlement_value,
            realized_target_settlement_value=target_settlement_event,
            strategy_label=strategy.name,
            inner_model_label=getattr(inner_model, "name", type(inner_model).__name__),
            outer_model_label=str(getattr(state, "model_name", None) or "outer_model"),
        ),
    )


def _exercise_policy_values(exercise_policy, time_idx: int, n_paths: int, column: str) -> np.ndarray:
    rows = exercise_policy.table[exercise_policy.table["time_idx"].to_numpy(dtype=np.int64) == int(time_idx)]
    values = np.full(n_paths, np.nan, dtype=np.float64)
    if rows.empty or column not in rows.columns:
        return values
    path_ids = rows["path_id"].to_numpy(dtype=np.int64)
    values[path_ids] = rows[column].to_numpy(dtype=np.float64)
    return values


__all__ = [
    "StrategyMonitorEvent",
    "exercise_index_map",
    "resolve_exercise_event",
    "schedule_mask",
    "settlement_index",
    "train_schedule_mask",
]
