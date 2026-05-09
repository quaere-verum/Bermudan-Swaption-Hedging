from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from rates_hedging.core.artifacts import OuterSimulationArtifacts
from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.instruments.base import Instrument
from rates_hedging.models.inner.base import InnerPricingModel


@dataclass(frozen=True)
class StrategyMonitorEvent:
    active_mask: np.ndarray
    exercise_mask: np.ndarray
    target_settlement_value: np.ndarray
    exercise_value: np.ndarray | None = None
    continuation_value: np.ndarray | None = None
    boundary_distance: np.ndarray | None = None


@dataclass(frozen=True)
class StrategyCapabilities:
    """Declarative strategy metadata used by registries and comparison workflows."""

    name: str
    category: str
    requires_training: bool = False
    generates_hedge_instruments: bool = False
    uses_dynamic_rebalancing: bool = False
    uses_residual_overlay: bool = False
    exposure_families: tuple[str, ...] = ()
    diagnostics_tables: tuple[str, ...] = ()


class HedgeStrategy(Protocol):
    """Batched hedge strategy interface."""

    name: str

    def initialize_batch(
        self,
        target: Instrument,
        hedge_instruments: list[Instrument],
        state: MarketStateBatch,
        inner_model: InnerPricingModel,
    ) -> np.ndarray:
        ...

    def rebalance_batch(
        self,
        time_idx: int,
        target: Instrument,
        hedge_instruments: list[Instrument],
        state: MarketStateBatch,
        inner_model: InnerPricingModel,
        current_positions: np.ndarray,
    ) -> np.ndarray:
        ...

    def strategy_capabilities(self) -> StrategyCapabilities:
        ...


class BaseHedgeStrategy:
    """Base strategy with a no-op retraining hook for future semi-static benchmarks."""

    name = "base_strategy"
    category = "base"
    requires_training = False
    generates_hedge_instruments_flag = False
    uses_dynamic_rebalancing = False
    uses_residual_overlay = False
    exposure_families: tuple[str, ...] = ()
    diagnostics_tables: tuple[str, ...] = ()

    def strategy_capabilities(self) -> StrategyCapabilities:
        return StrategyCapabilities(
            name=self.name,
            category=self.category,
            requires_training=self.requires_training,
            generates_hedge_instruments=self.generates_hedge_instruments_flag,
            uses_dynamic_rebalancing=self.uses_dynamic_rebalancing,
            uses_residual_overlay=self.uses_residual_overlay,
            exposure_families=tuple(self.exposure_families),
            diagnostics_tables=tuple(self.diagnostics_tables),
        )

    def on_train_time(
        self,
        *,
        time_idx: int,
        target: Instrument,
        hedge_instruments: list[Instrument],
        state: MarketStateBatch,
        inner_model: InnerPricingModel,
        outer_artifacts: OuterSimulationArtifacts,
    ) -> None:
        """
        Optional hook for inner-simulation retraining.

        Later semi-static benchmark strategies can use this to fit continuation-replication
        portfolios on an inner model at exercise or monitor dates, then deploy those weights on
        the shared outer paths without changing the accounting engine.
        """

        del time_idx, target, hedge_instruments, state, inner_model, outer_artifacts

    def initial_target_premium_batch(self, state: MarketStateBatch) -> np.ndarray | None:
        del state
        return None

    def initial_hedge_cost_batch(
        self,
        state: MarketStateBatch,
        inner_model: InnerPricingModel,
    ) -> np.ndarray:
        del inner_model
        return np.zeros(state.batch_shape, dtype=np.float64)

    def generated_hedge_instruments(self) -> list[Instrument]:
        return []

    def hedge_universe_metadata_frame(self) -> pd.DataFrame | None:
        return None

    def monitor_event_batch(
        self,
        *,
        time_idx: int,
        target: Instrument,
        state: MarketStateBatch,
        inner_model: InnerPricingModel,
        active_mask: np.ndarray,
    ) -> StrategyMonitorEvent | None:
        del time_idx
        try:
            from rates_hedging.instruments.bermudan import BermudanSwaption
        except ImportError:  # pragma: no cover - defensive only
            return None
        if not isinstance(target, BermudanSwaption):
            del target, state, inner_model, active_mask
            return None

        immediate = target.immediate_exercise_value_batch(state.time, state, inner_model)
        future_exercise_times = target.exercise_times[target.exercise_times > state.time + 1.0e-12]
        if future_exercise_times.size == 0:
            continuation = np.zeros(state.batch_shape, dtype=np.float64)
        else:
            remaining_target = BermudanSwaption(
                instrument_id=f"{target.instrument_id}_remaining_after_{state.time:g}",
                exercise_times=future_exercise_times,
                underlying_swap=target.underlying_swap,
                option_type=target.option_type,
            )
            continuation = inner_model.value_batch(remaining_target, state.time, state)
        exercise_mask = active_mask & (immediate >= continuation)
        return StrategyMonitorEvent(
            active_mask=active_mask,
            exercise_mask=exercise_mask,
            target_settlement_value=np.maximum(immediate, 0.0),
            exercise_value=immediate,
            continuation_value=continuation,
            boundary_distance=continuation - immediate,
        )

    def export_training_tables(self) -> dict[str, pd.DataFrame]:
        return {}
