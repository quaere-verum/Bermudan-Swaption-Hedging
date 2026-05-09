from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rates_hedging.core.swaption_cube import NormalVolCube


@dataclass(frozen=True)
class MarketStateBatch:
    """
    Batched realized market state used by inner pricing models.

    Attributes
    ----------
    time:
        Scalar valuation time.
    path_indices:
        Array of shape `(n_paths,)`.
    curve_node_times:
        Array of shape `(n_curve_nodes,)`.
    zero_rates:
        Array of shape `(n_paths, n_curve_nodes)`.
    cash_numeraire:
        Array of shape `(n_paths,)`.
    calibration_curve_node_times:
        Optional curve tenor grid used to calibrate affine-model deterministic backbones.
        Falls back to `curve_node_times` when absent.
    calibration_zero_rates:
        Optional curve used to calibrate affine-model deterministic backbones.
        Falls back to `zero_rates` when absent.
    factor_values:
        Optional array of shape `(n_paths, n_factors)`.
    coterminal_swap_rates:
        Optional SMBM primary state with shape `(n_paths, n_coterminal)`.
    adapter_coterminal_swap_rates:
        Optional coterminal rates implied by the SMBM compatibility curve adapter,
        with shape `(n_paths, n_coterminal)`.
    bergomi_variances:
        Optional SMBM variance state with shape `(n_paths, n_coterminal)`.
    funding_discount_to_terminal:
        Optional deterministic terminal-bond discount factor `P(t, T)` with shape `(n_paths,)`.
    """

    time: float
    path_indices: np.ndarray
    curve_node_times: np.ndarray
    zero_rates: np.ndarray
    cash_numeraire: np.ndarray
    calibration_curve_node_times: np.ndarray | None = None
    calibration_zero_rates: np.ndarray | None = None
    factor_values: np.ndarray | None = None
    model_name: str | None = None
    model_params: dict[str, Any] | None = None
    swaption_cube: NormalVolCube | None = None
    coterminal_swap_rates: np.ndarray | None = None
    adapter_coterminal_swap_rates: np.ndarray | None = None
    bergomi_variances: np.ndarray | None = None
    funding_discount_to_terminal: np.ndarray | None = None

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return tuple(self.zero_rates.shape[:-1])

    @property
    def n_paths(self) -> int:
        return int(self.zero_rates.shape[0])

    @property
    def resolved_calibration_curve_node_times(self) -> np.ndarray:
        return (
            self.curve_node_times
            if self.calibration_curve_node_times is None
            else np.asarray(self.calibration_curve_node_times, dtype=np.float64)
        )

    @property
    def resolved_calibration_zero_rates(self) -> np.ndarray:
        return (
            self.zero_rates
            if self.calibration_zero_rates is None
            else np.asarray(self.calibration_zero_rates, dtype=np.float64)
        )

    def with_zero_rates(
        self,
        zero_rates: np.ndarray,
        *,
        update_calibration: bool = True,
    ) -> "MarketStateBatch":
        next_zero_rates = np.asarray(zero_rates, dtype=np.float64)
        return MarketStateBatch(
            time=self.time,
            path_indices=self.path_indices,
            curve_node_times=self.curve_node_times,
            zero_rates=next_zero_rates,
            cash_numeraire=self.cash_numeraire,
            calibration_curve_node_times=(
                self.resolved_calibration_curve_node_times if update_calibration else self.calibration_curve_node_times
            ),
            calibration_zero_rates=(next_zero_rates if update_calibration else self.calibration_zero_rates),
            factor_values=self.factor_values,
            model_name=self.model_name,
            model_params=self.model_params,
            swaption_cube=self.swaption_cube,
            coterminal_swap_rates=self.coterminal_swap_rates,
            adapter_coterminal_swap_rates=self.adapter_coterminal_swap_rates,
            bergomi_variances=self.bergomi_variances,
            funding_discount_to_terminal=self.funding_discount_to_terminal,
        )

    def with_calibration_curve(
        self,
        calibration_curve_node_times: np.ndarray,
        calibration_zero_rates: np.ndarray,
    ) -> "MarketStateBatch":
        return MarketStateBatch(
            time=self.time,
            path_indices=self.path_indices,
            curve_node_times=self.curve_node_times,
            zero_rates=self.zero_rates,
            cash_numeraire=self.cash_numeraire,
            calibration_curve_node_times=np.asarray(calibration_curve_node_times, dtype=np.float64),
            calibration_zero_rates=np.asarray(calibration_zero_rates, dtype=np.float64),
            factor_values=self.factor_values,
            model_name=self.model_name,
            model_params=self.model_params,
            swaption_cube=self.swaption_cube,
            coterminal_swap_rates=self.coterminal_swap_rates,
            adapter_coterminal_swap_rates=self.adapter_coterminal_swap_rates,
            bergomi_variances=self.bergomi_variances,
            funding_discount_to_terminal=self.funding_discount_to_terminal,
        )

    def with_factor_values(self, factor_values: np.ndarray) -> "MarketStateBatch":
        return MarketStateBatch(
            time=self.time,
            path_indices=self.path_indices,
            curve_node_times=self.curve_node_times,
            zero_rates=self.zero_rates,
            cash_numeraire=self.cash_numeraire,
            calibration_curve_node_times=self.calibration_curve_node_times,
            calibration_zero_rates=self.calibration_zero_rates,
            factor_values=np.asarray(factor_values, dtype=np.float64),
            model_name=self.model_name,
            model_params=self.model_params,
            swaption_cube=self.swaption_cube,
            coterminal_swap_rates=self.coterminal_swap_rates,
            adapter_coterminal_swap_rates=self.adapter_coterminal_swap_rates,
            bergomi_variances=self.bergomi_variances,
            funding_discount_to_terminal=self.funding_discount_to_terminal,
        )


@dataclass(frozen=True)
class MarketScenarioBatch:
    """
    Scenario-batched market state with a leading scenario axis.

    Attributes
    ----------
    zero_rates:
        Array of shape `(n_scenarios, n_paths, n_curve_nodes)`.
    cash_numeraire:
        Array broadcast-compatible with `(n_scenarios, n_paths)`.
    calibration_curve_node_times:
        Optional tenor grid used to calibrate affine-model deterministic backbones.
        Falls back to `curve_node_times` when absent.
    calibration_zero_rates:
        Optional calibration curve array. Falls back to `zero_rates` when absent.
    factor_values:
        Optional array of shape `(n_scenarios, n_paths, n_factors)`.
    coterminal_swap_rates:
        Optional SMBM primary state with shape `(n_scenarios, n_paths, n_coterminal)`.
    adapter_coterminal_swap_rates:
        Optional SMBM compatibility-curve implied rates with shape
        `(n_scenarios, n_paths, n_coterminal)`.
    bergomi_variances:
        Optional SMBM variance state with shape `(n_scenarios, n_paths, n_coterminal)`.
    funding_discount_to_terminal:
        Optional deterministic terminal-bond discount factor `P(t, T)` broadcast-compatible
        with `(n_scenarios, n_paths)`.
    """

    time: float
    path_indices: np.ndarray
    curve_node_times: np.ndarray
    zero_rates: np.ndarray
    cash_numeraire: np.ndarray
    calibration_curve_node_times: np.ndarray | None = None
    calibration_zero_rates: np.ndarray | None = None
    factor_values: np.ndarray | None = None
    model_name: str | None = None
    model_params: dict[str, Any] | None = None
    swaption_cube: NormalVolCube | None = None
    scenario_family: str = "base"
    scenario_names: tuple[str, ...] = ()
    scenario_metadata: tuple[dict[str, Any], ...] = ()
    coterminal_swap_rates: np.ndarray | None = None
    adapter_coterminal_swap_rates: np.ndarray | None = None
    bergomi_variances: np.ndarray | None = None
    funding_discount_to_terminal: np.ndarray | None = None

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return tuple(self.zero_rates.shape[:-1])

    @property
    def n_scenarios(self) -> int:
        return int(self.zero_rates.shape[0])

    @property
    def n_paths(self) -> int:
        return int(self.zero_rates.shape[1])

    @property
    def resolved_calibration_curve_node_times(self) -> np.ndarray:
        return (
            self.curve_node_times
            if self.calibration_curve_node_times is None
            else np.asarray(self.calibration_curve_node_times, dtype=np.float64)
        )

    @property
    def resolved_calibration_zero_rates(self) -> np.ndarray:
        return (
            self.zero_rates
            if self.calibration_zero_rates is None
            else np.asarray(self.calibration_zero_rates, dtype=np.float64)
        )

    def take_paths(self, path_indices: np.ndarray) -> "MarketScenarioBatch":
        selected_paths = np.asarray(path_indices, dtype=np.int64)
        cash_numeraire = np.asarray(self.cash_numeraire, dtype=np.float64)
        if cash_numeraire.ndim == 1:
            selected_cash = cash_numeraire[selected_paths]
        else:
            selected_cash = cash_numeraire[:, selected_paths]
        calibration_zero_rates = None
        if self.calibration_zero_rates is not None:
            calibration_zero_rates_array = np.asarray(self.calibration_zero_rates, dtype=np.float64)
            if calibration_zero_rates_array.ndim == 2:
                calibration_zero_rates = calibration_zero_rates_array[selected_paths]
            else:
                calibration_zero_rates = calibration_zero_rates_array[:, selected_paths, :]
        factor_values = None
        if self.factor_values is not None:
            factor_values = self.factor_values[:, selected_paths, :]
        coterminal_swap_rates = None
        if self.coterminal_swap_rates is not None:
            coterminal_swap_rates = self.coterminal_swap_rates[:, selected_paths, :]
        adapter_coterminal_swap_rates = None
        if self.adapter_coterminal_swap_rates is not None:
            adapter_coterminal_swap_rates = self.adapter_coterminal_swap_rates[:, selected_paths, :]
        bergomi_variances = None
        if self.bergomi_variances is not None:
            bergomi_variances = self.bergomi_variances[:, selected_paths, :]
        funding_discount_to_terminal = None
        if self.funding_discount_to_terminal is not None:
            funding_array = np.asarray(self.funding_discount_to_terminal, dtype=np.float64)
            if funding_array.ndim == 1:
                funding_discount_to_terminal = funding_array[selected_paths]
            else:
                funding_discount_to_terminal = funding_array[:, selected_paths]
        return MarketScenarioBatch(
            time=self.time,
            path_indices=selected_paths,
            curve_node_times=self.curve_node_times,
            zero_rates=self.zero_rates[:, selected_paths, :],
            cash_numeraire=selected_cash,
            calibration_curve_node_times=self.calibration_curve_node_times,
            calibration_zero_rates=calibration_zero_rates,
            factor_values=factor_values,
            model_name=self.model_name,
            model_params=self.model_params,
            swaption_cube=self.swaption_cube,
            scenario_family=self.scenario_family,
            scenario_names=self.scenario_names,
            scenario_metadata=self.scenario_metadata,
            coterminal_swap_rates=coterminal_swap_rates,
            adapter_coterminal_swap_rates=adapter_coterminal_swap_rates,
            bergomi_variances=bergomi_variances,
            funding_discount_to_terminal=funding_discount_to_terminal,
        )
