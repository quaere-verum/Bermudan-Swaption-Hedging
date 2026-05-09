from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rates_hedging.core.artifacts import OuterSimulationArtifacts
from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.hedges.overlays.exposure_solver import active_overlay_mask, solve_scaled_ridge_least_squares
from rates_hedging.hedges.semi_static.paper import PaperSemiStaticBondOptionStrategy
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.models.inner.base import BumpSpec
from rates_hedging.models.inner.bumping import ScenarioBundle, scenario_exposure_set


def _exposure_names_from_bump_spec(bump_spec: BumpSpec) -> tuple[str, ...]:
    if bump_spec.kind == "parallel_zero_rate":
        return ("parallel_zero_rate",)
    raise ValueError(f"Unsupported residual-delta bump kind: {bump_spec.kind}")


def _remaining_bermudan_target(target, time: float):
    if not isinstance(target, BermudanSwaption):
        return target
    remaining = target.exercise_times[target.exercise_times > time + 1.0e-12]
    if remaining.size == 0:
        return None
    return BermudanSwaption(
        instrument_id=f"{target.instrument_id}_remaining_after_{time:.10g}",
        exercise_times=remaining,
        underlying_swap=target.underlying_swap,
        option_type=target.option_type,
    )


def _instrument_end_time(instrument) -> float | None:
    if isinstance(instrument, BermudanSwaption):
        return float(instrument.exercise_times[-1])
    if hasattr(instrument, "expiry_time"):
        return float(instrument.expiry_time)
    if hasattr(instrument, "maturity_time"):
        return float(instrument.maturity_time)
    return None


def _scenario_exposure_set_for_instrument(
    *,
    instrument,
    state: MarketStateBatch,
    inner_model,
    bundle: ScenarioBundle,
    selected_names: tuple[str, ...] | None = None,
) -> tuple[list[str], np.ndarray]:
    if bundle.rate_group is None:
        raise ValueError("Residual hedge requires a rate scenario group.")
    values = inner_model.value_scenarios_batch(instrument, state.time, bundle.rate_group)
    exposure_set = scenario_exposure_set(values, bundle.rate_group)
    names = list(exposure_set.names)
    exposures = exposure_set.pnl_exposures
    if selected_names is None:
        return names, exposures
    selected_indices = []
    for name in selected_names:
        if name not in names:
            raise ValueError(f"Requested residual exposure {name!r} is not available in the scenario bundle.")
        selected_indices.append(names.index(name))
    return list(selected_names), exposures[..., selected_indices]


def _scenario_exposure_matrix(
    *,
    instruments: list,
    state: MarketStateBatch,
    inner_model,
    bundle: ScenarioBundle,
    selected_names: tuple[str, ...] | None = None,
) -> tuple[list[str], np.ndarray]:
    if not instruments:
        return [], np.zeros((state.n_paths, 0, 0), dtype=np.float64)
    names: list[str] | None = None
    exposures = []
    for instrument in instruments:
        current_names, current_exposures = _scenario_exposure_set_for_instrument(
            instrument=instrument,
            state=state,
            inner_model=inner_model,
            bundle=bundle,
            selected_names=selected_names,
        )
        if names is None:
            names = current_names
        elif current_names != names:
            raise ValueError("All residual hedge instruments must share the same rate exposure names.")
        exposures.append(current_exposures)
    return names or [], np.stack(exposures, axis=1)


@dataclass
class PaperSemiStaticResidualDeltaStrategy(PaperSemiStaticBondOptionStrategy):
    """Paper semi-static baseline with a dynamic rate-residual overlay."""

    bump_spec: BumpSpec = BumpSpec()
    ridge: float = 1.0e-10
    name: str = "paper_semi_static_residual_delta"
    category: str = "overlay"
    uses_dynamic_rebalancing: bool = True
    uses_residual_overlay: bool = True
    exposure_families: tuple[str, ...] = ("rates",)
    diagnostics_tables: tuple[str, ...] = (
        "portfolio_ladder",
        "semistatic_boundary_weighting_summary",
        "semistatic_instrument_universe_summary",
        "solver_diagnostics",
        "scenario_bundle_metadata",
    )

    def __init__(
        self,
        training_config: dict[str, Any] | None = None,
        bump_spec: BumpSpec = BumpSpec(),
        ridge: float = 1.0e-10,
        min_time_to_maturity: float = 1.0 / 365.0,
        exposure_norm_floor: float = 1.0e-8,
        mtm_floor: float = 1.0e-8,
        exposure_names: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        super().__init__(training_config=training_config)
        self.bump_spec = bump_spec
        self.ridge = float(ridge)
        self.min_time_to_maturity = float(min_time_to_maturity)
        self.exposure_norm_floor = float(exposure_norm_floor)
        self.mtm_floor = float(mtm_floor)
        self.exposure_names = (
            tuple(str(name) for name in exposure_names)
            if exposure_names is not None
            else _exposure_names_from_bump_spec(bump_spec)
        )
        self._bundle_log_frames: list[pd.DataFrame] = []
        self._solver_diagnostics_frames: list[pd.DataFrame] = []

    def on_train_time(
        self,
        *,
        time_idx: int,
        target,
        hedge_instruments,
        state: MarketStateBatch,
        inner_model,
        outer_artifacts: OuterSimulationArtifacts,
    ) -> None:
        super().on_train_time(
            time_idx=time_idx,
            target=target,
            hedge_instruments=hedge_instruments,
            state=state,
            inner_model=inner_model,
            outer_artifacts=outer_artifacts,
        )

    def initialize_batch(self, target, hedge_instruments, state, inner_model) -> np.ndarray:
        return self._target_positions(target, hedge_instruments, state, inner_model, phase="initialize")

    def rebalance_batch(
        self,
        time_idx,
        target,
        hedge_instruments,
        state,
        inner_model,
        current_positions,
    ) -> np.ndarray:
        del time_idx, current_positions
        return self._target_positions(target, hedge_instruments, state, inner_model, phase="rebalance")

    def _target_positions(self, target, hedge_instruments, state, inner_model, *, phase: str) -> np.ndarray:
        if self._ladder_positions is None:
            raise ValueError("Residual strategy must be trained before positions are requested.")
        generated_count = self._ladder_positions.shape[1]
        overlay_instruments = list(hedge_instruments[generated_count:])
        positions = np.zeros((state.n_paths, len(hedge_instruments)), dtype=np.float64)

        step_index = self._active_step_index_after_time(state.time)
        if step_index is not None:
            baseline_row = self._ladder_positions[step_index]
            positions[:, :generated_count] = baseline_row[None, :]
        else:
            baseline_row = np.zeros(generated_count, dtype=np.float64)

        if not overlay_instruments:
            return positions

        residual_target = _remaining_bermudan_target(target, state.time)
        if residual_target is None:
            return positions

        calibrated = inner_model.calibrate_market(state)
        bundle = calibrated.build_scenario_bundle(inner_model.bumping_config, families=("rates",))
        metadata = bundle.metadata_frame()
        if not metadata.empty:
            metadata = metadata.copy()
            metadata["strategy"] = self.name
            metadata["phase"] = phase
            metadata["time"] = state.time
            metadata["used_for_overlay_solve"] = metadata["pair_name"].isin(self.exposure_names)
            self._bundle_log_frames.append(metadata)

        names, target_exposure = _scenario_exposure_set_for_instrument(
            instrument=residual_target,
            state=state,
            inner_model=inner_model,
            bundle=bundle,
            selected_names=self.exposure_names,
        )
        generated_instruments = list(hedge_instruments[:generated_count])
        generated_names, generated_exposures = _scenario_exposure_matrix(
            instruments=generated_instruments,
            state=state,
            inner_model=inner_model,
            bundle=bundle,
            selected_names=self.exposure_names,
        )
        if generated_names and generated_names != names:
            raise ValueError("Generated baseline exposures do not match target exposure names.")
        baseline_exposure = np.einsum("i,pie->pe", baseline_row, generated_exposures)

        overlay_names, overlay_exposures = _scenario_exposure_matrix(
            instruments=overlay_instruments,
            state=state,
            inner_model=inner_model,
            bundle=bundle,
            selected_names=self.exposure_names,
        )
        if overlay_names != names:
            raise ValueError("Overlay exposures do not match target exposure names.")
        residual_exposure = target_exposure - baseline_exposure

        overlay_mtm = np.column_stack(
            [inner_model.value_batch(instrument, state.time, state) for instrument in overlay_instruments]
        )
        overlay_end_times = np.asarray([_instrument_end_time(instrument) for instrument in overlay_instruments], dtype=np.float64)
        overlay_positions = np.zeros((state.n_paths, len(overlay_instruments)), dtype=np.float64)
        diagnostics_records: list[dict[str, Any]] = []
        for path_idx in range(state.n_paths):
            exposure_norm = np.linalg.norm(overlay_exposures[path_idx], axis=-1)
            active_mask = active_overlay_mask(
                end_times=overlay_end_times,
                time=state.time,
                exposure_norm=exposure_norm,
                mtm_abs=np.abs(overlay_mtm[path_idx]),
                min_time_to_maturity=self.min_time_to_maturity,
                exposure_norm_floor=self.exposure_norm_floor,
                mtm_floor=self.mtm_floor,
            )
            if not np.any(active_mask):
                diagnostics_records.append(
                    {
                        "path_id": int(state.path_indices[path_idx]),
                        "time": float(state.time),
                        "phase": phase,
                        "step_index": -1 if step_index is None else int(step_index),
                        "active_instrument_ids": json.dumps([]),
                        "pruned_instrument_ids": json.dumps([inst.instrument_id for inst in overlay_instruments]),
                        "active_instrument_count": 0,
                        "effective_rank": 0,
                        "ridge_used": float(max(self.ridge, 0.0)),
                        "condition_ratio": float("inf"),
                        "scaled_residual_norm": float(np.linalg.norm(residual_exposure[path_idx])),
                        "post_fit_scaled_residual_norm": float(np.linalg.norm(residual_exposure[path_idx])),
                        "solution_norm": 0.0,
                    }
                )
                continue
            path_positions, solve_diag = solve_scaled_ridge_least_squares(
                residual_pnl=residual_exposure[path_idx],
                hedge_pnl_exposures=overlay_exposures[path_idx, active_mask, :],
                ridge=self.ridge,
            )
            overlay_positions[path_idx, active_mask] = path_positions
            diagnostics_records.append(
                {
                    "path_id": int(state.path_indices[path_idx]),
                    "time": float(state.time),
                    "phase": phase,
                    "step_index": -1 if step_index is None else int(step_index),
                    "active_instrument_ids": json.dumps([overlay_instruments[i].instrument_id for i in np.where(active_mask)[0]]),
                    "pruned_instrument_ids": json.dumps([overlay_instruments[i].instrument_id for i in np.where(~active_mask)[0]]),
                    "active_instrument_count": int(np.count_nonzero(active_mask)),
                    "effective_rank": int(solve_diag.effective_rank),
                    "ridge_used": float(solve_diag.ridge_used),
                    "condition_ratio": float(solve_diag.condition_ratio),
                    "scaled_residual_norm": float(solve_diag.scaled_residual_norm),
                    "post_fit_scaled_residual_norm": float(solve_diag.post_fit_scaled_residual_norm),
                    "solution_norm": float(solve_diag.solution_norm),
                }
            )
        positions[:, generated_count:] = overlay_positions
        if diagnostics_records:
            self._solver_diagnostics_frames.append(pd.DataFrame(diagnostics_records))
        return positions

    def export_training_tables(self) -> dict[str, pd.DataFrame]:
        tables = super().export_training_tables()
        if self._bundle_log_frames:
            tables = dict(tables)
            tables["scenario_bundle_metadata"] = pd.concat(self._bundle_log_frames, ignore_index=True)
        if self._solver_diagnostics_frames:
            tables = dict(tables)
            tables["solver_diagnostics"] = pd.concat(self._solver_diagnostics_frames, ignore_index=True)
        return tables
