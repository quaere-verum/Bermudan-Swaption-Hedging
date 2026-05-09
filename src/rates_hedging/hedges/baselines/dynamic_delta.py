from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from rates_hedging.hedges.interfaces import BaseHedgeStrategy
from rates_hedging.models.inner.bumping import BumpSpec, ScenarioBundle, exposure_by_name, scenario_exposure_set


def _exposure_name_from_bump_spec(bump_spec: BumpSpec) -> str:
    if bump_spec.kind == "parallel_zero_rate":
        return "parallel_zero_rate"
    raise ValueError(f"Unsupported delta-hedge bump kind: {bump_spec.kind}")


def scenario_bundle_deltas(
    *,
    target,
    hedge_instruments,
    state,
    inner_model,
    bump_spec: BumpSpec,
) -> tuple[np.ndarray, np.ndarray, ScenarioBundle]:
    """Compute target and hedge rate deltas from a shared reusable scenario bundle."""

    calibrated = inner_model.calibrate_market(state)
    bundle = calibrated.build_scenario_bundle(inner_model.bumping_config, families=("rates",))
    if bundle.rate_group is None:
        raise ValueError("Delta hedging requires a rate scenario group.")

    exposure_name = _exposure_name_from_bump_spec(bump_spec)
    target_values = inner_model.value_scenarios_batch(target, state.time, bundle.rate_group)
    target_delta = exposure_by_name(target_values, bundle.rate_group, exposure_name)

    if not hedge_instruments:
        hedge_deltas = np.zeros((state.n_paths, 0), dtype=np.float64)
    else:
        hedge_deltas = np.column_stack(
            [
                exposure_by_name(
                    inner_model.value_scenarios_batch(instrument, state.time, bundle.rate_group),
                    bundle.rate_group,
                    exposure_name,
                )
                for instrument in hedge_instruments
            ]
        )
    return target_delta, hedge_deltas, bundle


def solve_parallel_hedge(target_delta: np.ndarray, hedge_deltas: np.ndarray) -> np.ndarray:
    """Solve the minimum-norm hedge that matches a single parallel-rate exposure."""

    denom = np.sum(hedge_deltas * hedge_deltas, axis=1, keepdims=True)
    return np.divide(
        target_delta[:, None] * hedge_deltas,
        denom,
        out=np.zeros_like(hedge_deltas),
        where=denom > 1.0e-14,
    )


def scenario_bundle_exposures(
    *,
    target,
    hedge_instruments,
    state,
    inner_model,
    families: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, ScenarioBundle, tuple[str, ...]]:
    """Compute target and hedge PnL exposures from one reusable scenario bundle.

    Returns
    -------
    tuple
        ``target_exposures`` has shape ``(n_paths, n_exposures)`` and
        ``hedge_exposures`` has shape ``(n_paths, n_hedge_instruments, n_exposures)``.
    """

    calibrated = inner_model.calibrate_market(state)
    bundle = calibrated.build_scenario_bundle(inner_model.bumping_config, families=families)
    groups = []
    if "rates" in families and bundle.rate_group is not None:
        groups.append(bundle.rate_group)
    if "vols" in families and bundle.vol_group is not None:
        groups.append(bundle.vol_group)
    if not groups:
        return (
            np.zeros((state.n_paths, 0), dtype=np.float64),
            np.zeros((state.n_paths, len(hedge_instruments), 0), dtype=np.float64),
            bundle,
            tuple(),
        )

    target_blocks = []
    hedge_blocks = []
    exposure_names: list[str] = []
    for group in groups:
        target_values = inner_model.value_scenarios_batch(target, state.time, group)
        target_set = scenario_exposure_set(target_values, group)
        target_blocks.append(target_set.pnl_exposures)
        exposure_names.extend(target_set.names)

        if not hedge_instruments:
            hedge_blocks.append(np.zeros((state.n_paths, 0, len(target_set.names)), dtype=np.float64))
            continue

        instrument_blocks = []
        for instrument in hedge_instruments:
            instrument_values = inner_model.value_scenarios_batch(instrument, state.time, group)
            instrument_set = scenario_exposure_set(instrument_values, group)
            if instrument_set.names != target_set.names:
                raise ValueError("Target and hedge instruments produced incompatible scenario exposure names.")
            instrument_blocks.append(instrument_set.pnl_exposures)
        hedge_blocks.append(np.stack(instrument_blocks, axis=1))

    target_exposures = np.concatenate(target_blocks, axis=1)
    hedge_exposures = np.concatenate(hedge_blocks, axis=2)
    return target_exposures, hedge_exposures, bundle, tuple(exposure_names)


def solve_scenario_hedge(
    target_exposures: np.ndarray,
    hedge_exposures: np.ndarray,
    *,
    ridge: float = 1.0e-12,
) -> np.ndarray:
    """Solve a batched minimum-norm hedge against scenario PnL exposures."""

    if hedge_exposures.shape[1] == 0:
        return np.zeros((target_exposures.shape[0], 0), dtype=np.float64)
    if target_exposures.shape[1] == 0:
        return np.zeros(hedge_exposures.shape[:2], dtype=np.float64)
    gram = np.einsum("pie,pif->pef", hedge_exposures, hedge_exposures)
    diag = np.arange(gram.shape[1])
    gram[:, diag, diag] += float(max(ridge, 0.0))
    rhs = target_exposures
    try:
        exposure_weights = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        exposure_weights = np.einsum("pef,pf->pe", np.linalg.pinv(gram), rhs)
    return np.einsum("pie,pe->pi", hedge_exposures, exposure_weights)


@dataclass
class ParallelDeltaHedgeStrategy(BaseHedgeStrategy):
    bump_spec: BumpSpec = BumpSpec()
    name: str = "parallel_delta_hedge"
    category: str = "baseline"
    uses_dynamic_rebalancing: bool = True
    exposure_families: tuple[str, ...] = ("rates",)
    _bundle_log_frames: list[pd.DataFrame] = field(default_factory=list, init=False, repr=False)

    def _record_bundle(self, bundle: ScenarioBundle, *, state_time: float, phase: str) -> None:
        metadata = bundle.metadata_frame()
        if metadata.empty:
            return
        metadata = metadata.copy()
        metadata["strategy"] = self.name
        metadata["phase"] = phase
        metadata["time"] = state_time
        self._bundle_log_frames.append(metadata)

    def initialize_batch(self, target, hedge_instruments, state, inner_model) -> np.ndarray:
        target_delta, hedge_deltas, bundle = scenario_bundle_deltas(
            target=target,
            hedge_instruments=hedge_instruments,
            state=state,
            inner_model=inner_model,
            bump_spec=self.bump_spec,
        )
        self._record_bundle(bundle, state_time=state.time, phase="initialize")
        return solve_parallel_hedge(target_delta, hedge_deltas)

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
        target_delta, hedge_deltas, bundle = scenario_bundle_deltas(
            target=target,
            hedge_instruments=hedge_instruments,
            state=state,
            inner_model=inner_model,
            bump_spec=self.bump_spec,
        )
        self._record_bundle(bundle, state_time=state.time, phase="rebalance")
        return solve_parallel_hedge(target_delta, hedge_deltas)

    def export_training_tables(self) -> dict[str, pd.DataFrame]:
        if not self._bundle_log_frames:
            return {}
        return {"scenario_bundle_metadata": pd.concat(self._bundle_log_frames, ignore_index=True)}


@dataclass
class DynamicDeltaVegaHedgeStrategy(BaseHedgeStrategy):
    """Dynamic hedge matching rate and swaption-vol scenario PnL exposures."""

    ridge: float = 1.0e-12
    name: str = "dynamic_delta_vega_hedge"
    category: str = "baseline"
    uses_dynamic_rebalancing: bool = True
    exposure_families: tuple[str, ...] = ("rates", "vols")
    _bundle_log_frames: list[pd.DataFrame] = field(default_factory=list, init=False, repr=False)

    def _record_bundle(self, bundle: ScenarioBundle, *, state_time: float, phase: str, exposure_names: tuple[str, ...]) -> None:
        metadata = bundle.metadata_frame()
        if metadata.empty:
            return
        metadata = metadata.copy()
        metadata["strategy"] = self.name
        metadata["phase"] = phase
        metadata["time"] = state_time
        metadata["used_for_hedge_solve"] = metadata["pair_name"].isin(exposure_names)
        self._bundle_log_frames.append(metadata)

    def _target_positions(self, target, hedge_instruments, state, inner_model, *, phase: str) -> np.ndarray:
        target_exposures, hedge_exposures, bundle, exposure_names = scenario_bundle_exposures(
            target=target,
            hedge_instruments=hedge_instruments,
            state=state,
            inner_model=inner_model,
            families=("rates", "vols"),
        )
        self._record_bundle(bundle, state_time=state.time, phase=phase, exposure_names=exposure_names)
        return solve_scenario_hedge(target_exposures, hedge_exposures, ridge=self.ridge)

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

    def export_training_tables(self) -> dict[str, pd.DataFrame]:
        if not self._bundle_log_frames:
            return {}
        return {"scenario_bundle_metadata": pd.concat(self._bundle_log_frames, ignore_index=True)}
