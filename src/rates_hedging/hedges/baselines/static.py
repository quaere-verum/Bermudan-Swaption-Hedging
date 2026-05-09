from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rates_hedging.hedges.baselines.dynamic_delta import scenario_bundle_deltas, solve_parallel_hedge
from rates_hedging.hedges.interfaces import BaseHedgeStrategy
from rates_hedging.models.inner.base import BumpSpec


@dataclass
class StaticHedgeStrategy(BaseHedgeStrategy):
    """Static hedge with fixed weights, price-ratio weights, or a one-off delta fit."""

    mode: str = "delta"
    fixed_weights: list[float] | None = None
    bump_spec: BumpSpec = BumpSpec()
    name: str = "static_hedge"
    category: str = "baseline"
    exposure_families: tuple[str, ...] = ("rates",)
    _bundle_log_frames: list[pd.DataFrame] | None = None

    def __post_init__(self) -> None:
        self._bundle_log_frames = []

    def initialize_batch(self, target, hedge_instruments, state, inner_model) -> np.ndarray:
        n_paths = state.n_paths
        n_instruments = len(hedge_instruments)

        if self.fixed_weights is not None:
            weights = np.asarray(self.fixed_weights, dtype=np.float64)
            if weights.shape != (n_instruments,):
                raise ValueError("fixed_weights must match number of hedge instruments.")
            return np.broadcast_to(weights[None, :], (n_paths, n_instruments)).copy()

        if self.mode == "price_ratio":
            target_value = inner_model.value_batch(target, state.time, state)
            hedge_values = np.column_stack(
                [inner_model.value_batch(inst, state.time, state) for inst in hedge_instruments]
            )
            denom = np.sum(hedge_values * hedge_values, axis=1, keepdims=True)
            return np.divide(
                target_value[:, None] * hedge_values,
                denom,
                out=np.zeros_like(hedge_values),
                where=denom > 1.0e-14,
            )

        target_delta, hedge_deltas, bundle = scenario_bundle_deltas(
            target=target,
            hedge_instruments=hedge_instruments,
            state=state,
            inner_model=inner_model,
            bump_spec=self.bump_spec,
        )
        metadata = bundle.metadata_frame()
        if not metadata.empty and self._bundle_log_frames is not None:
            metadata = metadata.copy()
            metadata["strategy"] = self.name
            metadata["phase"] = "initialize"
            metadata["time"] = state.time
            self._bundle_log_frames.append(metadata)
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
        del time_idx, target, hedge_instruments, state, inner_model
        return current_positions

    def export_training_tables(self) -> dict[str, pd.DataFrame]:
        if not self._bundle_log_frames:
            return {}
        return {"scenario_bundle_metadata": pd.concat(self._bundle_log_frames, ignore_index=True)}
