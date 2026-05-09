"""Market-state compatibility wrapper and lean state views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rates_hedging.core.market_state import MarketScenarioBatch, MarketStateBatch


StateLike = MarketStateBatch | MarketScenarioBatch


@dataclass(frozen=True)
class MarketObservables:
    """Model-agnostic market observables needed by pricing and accounting."""

    time: float
    path_indices: np.ndarray
    curve_node_times: np.ndarray
    zero_rates: np.ndarray
    cash_numeraire: np.ndarray

    @classmethod
    def from_state(cls, state: StateLike) -> "MarketObservables":
        return cls(
            time=float(state.time),
            path_indices=np.asarray(state.path_indices, dtype=np.int64),
            curve_node_times=np.asarray(state.curve_node_times, dtype=np.float64),
            zero_rates=np.asarray(state.zero_rates, dtype=np.float64),
            cash_numeraire=np.asarray(state.cash_numeraire, dtype=np.float64),
        )


@dataclass(frozen=True)
class CalibrationView:
    """Curve used to calibrate/re-anchor an inner pricing model."""

    curve_node_times: np.ndarray
    zero_rates: np.ndarray

    @classmethod
    def from_state(cls, state: StateLike) -> "CalibrationView":
        return cls(
            curve_node_times=np.asarray(state.resolved_calibration_curve_node_times, dtype=np.float64),
            zero_rates=np.asarray(state.resolved_calibration_zero_rates, dtype=np.float64),
        )


@dataclass(frozen=True)
class ModelMetadata:
    """Model identity and parameter metadata carried with an outer artifact."""

    model_name: str | None
    model_params: dict[str, Any]

    @classmethod
    def from_state(cls, state: StateLike) -> "ModelMetadata":
        return cls(
            model_name=state.model_name,
            model_params={} if state.model_params is None else dict(state.model_params),
        )


def market_observables(state: StateLike) -> MarketObservables:
    """Return the model-agnostic observable view for a market state."""

    return MarketObservables.from_state(state)


def calibration_view(state: StateLike) -> CalibrationView:
    """Return the calibration-curve view for a market state."""

    return CalibrationView.from_state(state)


__all__ = [
    "CalibrationView",
    "MarketObservables",
    "MarketScenarioBatch",
    "MarketStateBatch",
    "ModelMetadata",
    "StateLike",
    "calibration_view",
    "market_observables",
]
