from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from rates_hedging.core.artifacts import OuterSimulationArtifacts
from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.hedges.interfaces import BaseHedgeStrategy
from rates_hedging.models.inner.affine_gaussian import AffineGaussianInnerModel
from rates_hedging.models.inner.bumping import scenario_exposure_set


@dataclass(frozen=True)
class RiskExplainResult:
    interval_table: pd.DataFrame
    bucket_table: pd.DataFrame
    regime_summary: pd.DataFrame
    exercise_summary: pd.DataFrame | None


def _position_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column.startswith("position__")]


def _column_to_instrument_id(column: str) -> str:
    return column.removeprefix("position__")


def _remaining_bermudan_target(target, time: float):
    try:
        from rates_hedging.instruments.bermudan import BermudanSwaption
    except ImportError:  # pragma: no cover - defensive only
        return None
    if not isinstance(target, BermudanSwaption):
        return None
    remaining = target.exercise_times[target.exercise_times > time + 1.0e-12]
    if remaining.size == 0:
        return None
    return BermudanSwaption(
        instrument_id=f"{target.instrument_id}_remaining_after_{time:g}",
        exercise_times=remaining,
        underlying_swap=target.underlying_swap,
        option_type=target.option_type,
    )


def _bucket_moves(start_state: MarketStateBatch, end_state: MarketStateBatch, pair_names: Iterable[str]) -> dict[str, np.ndarray]:
    start_rates = np.asarray(start_state.zero_rates, dtype=np.float64)
    end_rates = np.asarray(end_state.zero_rates, dtype=np.float64)
    rate_diff = end_rates - start_rates
    moves: dict[str, np.ndarray] = {}
    if "parallel_zero_rate" in pair_names:
        moves["parallel_zero_rate"] = np.mean(rate_diff, axis=1)
    for name in pair_names:
        if not name.startswith("key_rate_"):
            continue
        node_label = name.removeprefix("key_rate_").replace("p", ".")
        try:
            node_time = float(node_label)
        except ValueError:
            continue
        matches = np.where(np.isclose(start_state.curve_node_times, node_time, atol=1.0e-10))[0]
        if matches.size == 0:
            continue
        moves[name] = rate_diff[:, int(matches[0])]
    return moves


def build_risk_explain(
    *,
    target,
    hedge_instruments: list,
    strategy: BaseHedgeStrategy,
    inner_model: AffineGaussianInnerModel,
    outer_artifacts: OuterSimulationArtifacts,
    sparse_trajectory: pd.DataFrame | None,
    position_trajectory: pd.DataFrame | None,
) -> RiskExplainResult:
    """
    Build a front-office style PnL explain for the held hedge book.

    The explain is policy-agnostic. It uses the logged hedge positions, the same
    inner-model scenario bundle used for deltas, and the realized outer curve
    moves between monitoring dates.
    """

    del strategy
    if sparse_trajectory is None or position_trajectory is None:
        raise ValueError("Risk explain requires both sparse and position trajectories.")

    position_cols = _position_columns(position_trajectory)

    position_frame = position_trajectory.copy()
    sparse_frame = sparse_trajectory.copy()
    position_frame["end_time_idx"] = position_frame["time_idx"] + 1
    sparse_frame = sparse_frame.rename(columns={"time_idx": "end_time_idx", "time": "end_time"})

    start_mask = position_frame["time_idx"] < outer_artifacts.times.shape[0] - 1
    interval_frame = position_frame.loc[start_mask].merge(
        sparse_frame,
        on=["path_id", "end_time_idx"],
        suffixes=("_start", "_end"),
        how="inner",
    )
    if interval_frame.empty:
        raise ValueError("Unable to align sparse and position trajectories for risk explain.")

    bucket_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []

    for time_idx in sorted(interval_frame["time_idx"].unique()):
        start_state = outer_artifacts.state_batch(int(time_idx))
        end_state = outer_artifacts.state_batch(int(time_idx) + 1)

        start_rows = interval_frame[interval_frame["time_idx"] == time_idx].copy()
        start_rows["path_id"] = start_rows["path_id"].astype(np.int64)
        positions = start_rows[position_cols].to_numpy(dtype=np.float64)

        calibrated = inner_model.calibrate_market(start_state)
        bundle = calibrated.build_scenario_bundle(inner_model.bumping_config, families=("rates",))
        rate_group = bundle.rate_group
        if rate_group is None:
            raise ValueError("Risk explain requires a rate scenario group.")

        pair_names = tuple(pair.name for pair in rate_group.pairs)
        rate_moves = _bucket_moves(start_state, end_state, pair_names)

        if hedge_instruments:
            hedge_exposures = []
            for instrument in hedge_instruments:
                values = inner_model.value_scenarios_batch(instrument, start_state.time, rate_group)
                exposure_set = scenario_exposure_set(values, rate_group)
                hedge_exposures.append(exposure_set.raw_exposures)
            hedge_exposures_array = np.stack(hedge_exposures, axis=1)
            book_exposure = np.einsum("pi,pib->pb", positions, hedge_exposures_array)
        else:
            hedge_exposures_array = np.zeros((start_state.n_paths, 0, len(pair_names)), dtype=np.float64)
            book_exposure = np.zeros((start_state.n_paths, len(pair_names)), dtype=np.float64)

        if pair_names:
            bucket_move_matrix = np.column_stack([rate_moves.get(name, np.zeros(start_state.n_paths)) for name in pair_names])
        else:
            bucket_move_matrix = np.zeros((start_state.n_paths, 0), dtype=np.float64)
        bucket_pnl = book_exposure * bucket_move_matrix
        explained_pnl = bucket_pnl.sum(axis=1)

        held_interval_pnl = (
            start_rows["wealth_before_target_settlement_end"].to_numpy(dtype=np.float64)
            - start_rows["wealth_after_target_settlement"].to_numpy(dtype=np.float64)
        )
        residual_pnl = held_interval_pnl - explained_pnl

        exercise_gap = np.full(start_state.n_paths, np.nan, dtype=np.float64)
        exercise_value = np.full(start_state.n_paths, np.nan, dtype=np.float64)
        continuation_value = np.full(start_state.n_paths, np.nan, dtype=np.float64)
        if hasattr(target, "exercise_times") and np.any(np.isclose(target.exercise_times, end_state.time, atol=1.0e-10)):
            immediate = target.immediate_exercise_value_batch(end_state.time, end_state, inner_model)
            remaining_target = _remaining_bermudan_target(target, end_state.time)
            if remaining_target is None:
                continuation = np.zeros_like(immediate)
            else:
                continuation = inner_model.value_batch(remaining_target, end_state.time, end_state)
            exercise_gap = immediate - continuation
            exercise_value = immediate
            continuation_value = continuation

        for idx, bucket_name in enumerate(pair_names):
            bucket_rows.extend(
                {
                    "path_id": int(start_rows.iloc[path_idx]["path_id"]),
                    "time_idx": int(time_idx),
                    "start_time": float(start_state.time),
                    "end_time_idx": int(time_idx) + 1,
                    "end_time": float(end_state.time),
                    "bucket_name": bucket_name,
                    "bucket_move": float(bucket_move_matrix[path_idx, idx]),
                    "bucket_exposure": float(book_exposure[path_idx, idx]),
                    "bucket_pnl": float(bucket_pnl[path_idx, idx]),
                }
                for path_idx in range(start_rows.shape[0])
            )

        for path_idx in range(start_rows.shape[0]):
            active_mask = bool(start_rows.iloc[path_idx].get("active_mask", True))
            exercised = bool(start_rows.iloc[path_idx].get("exercised", False))
            if not active_mask:
                exercise_gap[path_idx] = np.nan
                exercise_value[path_idx] = np.nan
                continuation_value[path_idx] = np.nan
            interval_rows.append(
                {
                    "path_id": int(start_rows.iloc[path_idx]["path_id"]),
                    "time_idx": int(time_idx),
                    "start_time": float(start_state.time),
                    "end_time_idx": int(time_idx) + 1,
                    "end_time": float(end_state.time),
                    "held_interval_pnl": float(held_interval_pnl[path_idx]),
                    "explained_pnl": float(explained_pnl[path_idx]),
                    "residual_pnl": float(residual_pnl[path_idx]),
                    "active_mask": active_mask,
                    "exercised": exercised,
                    "exercise_gap": float(exercise_gap[path_idx]),
                    "exercise_value": float(exercise_value[path_idx]),
                    "continuation_value": float(continuation_value[path_idx]),
                    "absolute_residual_pnl": float(abs(residual_pnl[path_idx])),
                    "absolute_explained_pnl": float(abs(explained_pnl[path_idx])),
                }
            )

    interval_table = pd.DataFrame(interval_rows)
    bucket_table = pd.DataFrame(bucket_rows)

    regime_table = interval_table.copy()
    regime_table["interval_kind"] = np.where(np.isfinite(regime_table["exercise_gap"]), "exercise_date", "regular")
    regime_table["residual_abs_gt_1bp"] = regime_table["absolute_residual_pnl"] > 1.0
    regime_summary = (
        regime_table.groupby(["interval_kind", "active_mask"], dropna=False)
        .agg(
            n_rows=("path_id", "size"),
            mean_held_interval_pnl=("held_interval_pnl", "mean"),
            mean_explained_pnl=("explained_pnl", "mean"),
            mean_residual_pnl=("residual_pnl", "mean"),
            rmse_residual_pnl=("residual_pnl", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            mae_residual_pnl=("absolute_residual_pnl", "mean"),
            mean_exercise_gap=("exercise_gap", "mean"),
        )
        .reset_index()
    )

    exercise_summary = None
    if np.any(np.isfinite(interval_table["exercise_gap"].to_numpy(dtype=np.float64))):
        exercise_summary = (
            interval_table[np.isfinite(interval_table["exercise_gap"].to_numpy(dtype=np.float64))]
            .groupby(["end_time"], dropna=False)
            .agg(
                n_rows=("path_id", "size"),
                mean_exercise_gap=("exercise_gap", "mean"),
                mae_exercise_gap=("exercise_gap", lambda x: float(np.mean(np.abs(x)))),
                mean_exercise_value=("exercise_value", "mean"),
                mean_continuation_value=("continuation_value", "mean"),
                mean_residual_pnl=("residual_pnl", "mean"),
                mae_residual_pnl=("absolute_residual_pnl", "mean"),
            )
            .reset_index()
        )

    return RiskExplainResult(
        interval_table=interval_table,
        bucket_table=bucket_table,
        regime_summary=regime_summary,
        exercise_summary=exercise_summary,
    )
