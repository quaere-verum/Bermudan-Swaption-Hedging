from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from rates_hedging.core.curves import discount_factors_batch, interpolate_zero_rates_batch
from rates_hedging.core.arrays import flatten_leading_dims
from rates_hedging.core.market_state import MarketScenarioBatch, MarketStateBatch
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.instruments.bond import ZeroCouponBond, ZeroCouponBondOption
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.markets.state import calibration_view
from rates_hedging.models.inner.base import InnerPricingModel
from rates_hedging.models.inner.bumping import CalibratedInnerMarket

if TYPE_CHECKING:
    from rates_hedging.instruments.base import Instrument

StateLike = MarketStateBatch | MarketScenarioBatch


@dataclass(frozen=True)
class CalibrationCurveBatch:
    """
    Scenario/path batched curve used as the affine deterministic pricing backbone.

    `zero_rates` has shape `(..., n_nodes)` and `node_times` has shape `(n_nodes,)`.
    Observed market zero rates may differ from this curve under affine bump scenarios.
    """

    node_times: np.ndarray
    zero_rates: np.ndarray

    @classmethod
    def from_state(cls, state: StateLike) -> "CalibrationCurveBatch":
        view = calibration_view(state)
        return cls(
            node_times=view.curve_node_times,
            zero_rates=view.zero_rates,
        )

    def interpolate(self, target_times: np.ndarray) -> np.ndarray:
        return interpolate_zero_rates_batch(
            np.asarray(self.zero_rates, dtype=np.float64),
            np.asarray(self.node_times, dtype=np.float64),
            np.asarray(target_times, dtype=np.float64),
        )

    def discount_factors(self, target_times: np.ndarray) -> np.ndarray:
        return discount_factors_batch(
            np.asarray(self.zero_rates, dtype=np.float64),
            np.asarray(self.node_times, dtype=np.float64),
            np.asarray(target_times, dtype=np.float64),
        )

    def instantaneous_forward(self, target_time: float) -> np.ndarray:
        tenor = max(float(target_time), 0.0)
        eps = min(1.0e-4, 0.5 * tenor) if tenor > 1.0e-8 else 1.0e-5
        left = max(tenor - eps, 0.0)
        right = tenor + eps
        zero_rates = self.interpolate(np.asarray([left, right], dtype=np.float64))
        y_left = left * zero_rates[..., 0]
        y_right = right * zero_rates[..., 1]
        return (y_right - y_left) / max(right - left, 1.0e-12)

    def flatten(self) -> tuple["CalibrationCurveBatch", tuple[int, ...]]:
        flat_zero_rates, leading_shape = flatten_leading_dims(self.zero_rates, name="calibration_zero_rates")
        return CalibrationCurveBatch(self.node_times, flat_zero_rates), leading_shape


class AffineGaussianCalibratedMarket(CalibratedInnerMarket):
    """Calibrated-market wrapper whose rate scenarios shock the affine calibration curve only."""

    def _rate_shock_state_arrays(self, shock):
        shifted_zero_rates = np.array(self.state.zero_rates, copy=True)
        shifted_calibration_zero_rates = np.array(self.state.resolved_calibration_zero_rates, copy=True)
        direction = shock.size if shock.direction == "up" else -shock.size

        if shock.kind == "parallel_zero_rate":
            shifted_calibration_zero_rates += direction
        else:
            node_index = self._calibration_node_index(float(shock.node_time))
            shifted_calibration_zero_rates[:, node_index] += direction

        shifted_factors = None
        if self.state.factor_values is not None:
            shifted_factors = np.array(self.state.factor_values, copy=True)
        return shifted_zero_rates, shifted_calibration_zero_rates, shifted_factors

    def _calibration_node_index(self, node_time: float) -> int:
        nodes = calibration_view(self.state).curve_node_times
        matches = np.where(np.isclose(nodes, node_time, atol=1.0e-10))[0]
        if matches.size == 0:
            raise ValueError(f"Calibration node {node_time} is not present on the affine curve grid.")
        return int(matches[0])


class AffineGaussianInnerModel(InnerPricingModel):
    """Base class for affine-Gaussian models with analytical bond pricing hooks."""

    name = "affine_gaussian"

    def __init__(
        self,
        *,
        initial_curve_node_times: np.ndarray,
        initial_zero_rates: np.ndarray,
        pricing_priority: tuple[str, ...] = ("analytical", "tree", "monte_carlo"),
        allow_monte_carlo_fallback: bool = False,
        bumping_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            pricing_priority=pricing_priority,
            allow_monte_carlo_fallback=allow_monte_carlo_fallback,
            bumping_config=bumping_config,
        )
        self.initial_curve_node_times = np.asarray(initial_curve_node_times, dtype=np.float64)
        self.initial_zero_rates = np.asarray(initial_zero_rates, dtype=np.float64)

    def calibrate_market(self, state: MarketStateBatch) -> CalibratedInnerMarket:
        return AffineGaussianCalibratedMarket(self, state)

    @property
    def n_factors(self) -> int:
        raise NotImplementedError

    @property
    def model_params(self) -> dict[str, Any]:
        raise NotImplementedError

    def initial_zero_rate(self, maturity_time: np.ndarray | float) -> np.ndarray:
        maturity = np.asarray(maturity_time, dtype=np.float64)
        return np.interp(
            maturity,
            self.initial_curve_node_times,
            self.initial_zero_rates,
            left=self.initial_zero_rates[0],
            right=self.initial_zero_rates[-1],
        )

    def initial_discount(self, maturity_time: np.ndarray | float) -> np.ndarray:
        maturity = np.asarray(maturity_time, dtype=np.float64)
        return np.exp(-self.initial_zero_rate(maturity) * np.maximum(maturity, 0.0))

    def initial_forward(self, maturity_time: float) -> float:
        if maturity_time <= 1.0e-8:
            return float(np.asarray(self.initial_zero_rate(0.0)).reshape(-1)[0])
        eps = min(1.0e-4, 0.5 * maturity_time)
        left = max(maturity_time - eps, 0.0)
        right = maturity_time + eps
        y_left = left * self.initial_zero_rate(left)
        y_right = right * self.initial_zero_rate(right)
        return float((y_right - y_left) / max(right - left, 1.0e-12))

    def calibration_curve_node_times(self, state: StateLike) -> np.ndarray:
        return calibration_view(state).curve_node_times

    def calibration_zero_rates(self, state: StateLike) -> np.ndarray:
        return calibration_view(state).zero_rates

    def calibration_curve_batch(self, state: StateLike) -> CalibrationCurveBatch:
        return CalibrationCurveBatch.from_state(state)

    def calibration_zero_rate_batch(
        self,
        state: StateLike,
        target_times: np.ndarray,
    ) -> np.ndarray:
        return self.calibration_curve_batch(state).interpolate(target_times)

    def calibration_discount_factors_batch(
        self,
        state: StateLike,
        target_times: np.ndarray,
    ) -> np.ndarray:
        return self.calibration_curve_batch(state).discount_factors(target_times)

    def calibration_forward_batch(
        self,
        state: StateLike,
        target_time: float,
    ) -> np.ndarray:
        return self.calibration_curve_batch(state).instantaneous_forward(target_time)

    def local_curve_discount_factors_batch(
        self,
        curve_node_times: np.ndarray,
        curve_zero_rates: np.ndarray,
        target_times: np.ndarray,
    ) -> np.ndarray:
        return CalibrationCurveBatch(curve_node_times, curve_zero_rates).discount_factors(target_times)

    def local_curve_forward_batch(
        self,
        curve_node_times: np.ndarray,
        curve_zero_rates: np.ndarray,
        target_time: float,
    ) -> np.ndarray:
        return CalibrationCurveBatch(curve_node_times, curve_zero_rates).instantaneous_forward(target_time)

    def state_from_factor_values(
        self,
        *,
        time: float,
        factor_values: np.ndarray,
        curve_node_times: np.ndarray,
        path_indices: np.ndarray | None = None,
        cash_numeraire: np.ndarray | None = None,
        calibration_curve_node_times: np.ndarray | None = None,
        calibration_zero_rates: np.ndarray | None = None,
    ) -> MarketStateBatch:
        factor_values_2d = np.asarray(factor_values, dtype=np.float64)
        if factor_values_2d.ndim == 1:
            factor_values_2d = factor_values_2d[:, None]
        if path_indices is None:
            path_indices = np.arange(factor_values_2d.shape[0], dtype=np.int64)
        if cash_numeraire is None:
            cash_numeraire = np.ones(factor_values_2d.shape[0], dtype=np.float64)
        curve_nodes = np.asarray(curve_node_times, dtype=np.float64)
        calibration_nodes = (
            curve_nodes if calibration_curve_node_times is None else np.asarray(calibration_curve_node_times, dtype=np.float64)
        )
        temp_state = MarketStateBatch(
            time=float(time),
            path_indices=np.asarray(path_indices, dtype=np.int64),
            curve_node_times=curve_nodes,
            zero_rates=np.zeros((factor_values_2d.shape[0], curve_nodes.shape[0]), dtype=np.float64),
            cash_numeraire=np.asarray(cash_numeraire, dtype=np.float64),
            calibration_curve_node_times=calibration_nodes,
            calibration_zero_rates=(
                None if calibration_zero_rates is None else np.asarray(calibration_zero_rates, dtype=np.float64)
            ),
            factor_values=factor_values_2d,
            model_name=self.name,
            model_params=self.model_params,
        )
        maturity_times = float(time) + curve_nodes
        bond_prices = self.model_implied_bond_prices_from_factors(float(time), factor_values_2d, maturity_times)
        safe_tenors = np.where(curve_nodes > 1.0e-12, curve_nodes, np.nan)
        zero_rates = -np.log(np.maximum(bond_prices, 1.0e-14)) / safe_tenors[None, :]
        zero_rates = np.nan_to_num(zero_rates, nan=0.0)
        return MarketStateBatch(
            time=float(time),
            path_indices=np.asarray(path_indices, dtype=np.int64),
            curve_node_times=curve_nodes,
            zero_rates=zero_rates,
            cash_numeraire=np.asarray(cash_numeraire, dtype=np.float64),
            calibration_curve_node_times=calibration_nodes,
            calibration_zero_rates=(
                zero_rates if calibration_zero_rates is None else np.asarray(calibration_zero_rates, dtype=np.float64)
            ),
            factor_values=factor_values_2d,
            model_name=self.name,
            model_params=self.model_params,
        )

    def bond_price_batch(
        self,
        valuation_time: float,
        state: StateLike,
        maturity_times: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError

    def bond_option_price_batch(
        self,
        valuation_time: float,
        state: StateLike,
        *,
        expiry_time: float,
        bond_maturity: float,
        strike: float,
        option_type: str,
    ) -> np.ndarray:
        raise NotImplementedError

    def conditional_factor_moments_batch(
        self,
        valuation_time: float,
        state: StateLike,
        horizon_time: float,
        measure_bond_maturity: float | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def simulate_monitor_factor_paths(
        self,
        state: MarketStateBatch,
        *,
        horizon_times: np.ndarray,
        n_paths: int,
        seed: int,
    ) -> np.ndarray:
        raise NotImplementedError

    def zero_rates_from_factor_values(
        self,
        *,
        valuation_time: float,
        factor_values: np.ndarray,
        curve_node_times: np.ndarray,
    ) -> np.ndarray:
        factor_values_2d = np.asarray(factor_values, dtype=np.float64)
        if factor_values_2d.ndim == 1:
            factor_values_2d = factor_values_2d[:, None]
        curve_nodes = np.asarray(curve_node_times, dtype=np.float64)
        temp_state = MarketStateBatch(
            time=float(valuation_time),
            path_indices=np.arange(factor_values_2d.shape[0], dtype=np.int64),
            curve_node_times=curve_nodes,
            zero_rates=np.zeros((factor_values_2d.shape[0], curve_nodes.shape[0]), dtype=np.float64),
            cash_numeraire=np.ones(factor_values_2d.shape[0], dtype=np.float64),
            calibration_curve_node_times=self.initial_curve_node_times,
            calibration_zero_rates=np.broadcast_to(
                self.initial_zero_rates[None, :],
                (factor_values_2d.shape[0], self.initial_zero_rates.shape[0]),
            ).copy(),
            factor_values=factor_values_2d,
            model_name=self.name,
            model_params=self.model_params,
        )
        maturity_times = float(valuation_time) + curve_nodes
        bond_prices = self.model_implied_bond_prices_from_factors(float(valuation_time), factor_values_2d, maturity_times)
        safe_tenors = np.where(curve_nodes > 1.0e-12, curve_nodes, np.nan)
        zero_rates = -np.log(np.maximum(bond_prices, 1.0e-14)) / safe_tenors[None, :]
        return np.nan_to_num(zero_rates, nan=0.0)

    def model_implied_bond_prices_from_factors(
        self,
        valuation_time: float,
        factor_values: np.ndarray,
        maturity_times: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError

    def discount_factors_batch(
        self,
        valuation_time: float,
        state: StateLike,
        maturity_times: np.ndarray,
    ) -> np.ndarray:
        return self.bond_price_batch(valuation_time, state, np.asarray(maturity_times, dtype=np.float64))

    def forward_rate_batch(
        self,
        valuation_time: float,
        state: StateLike,
        start_time: float,
        end_time: float,
    ) -> np.ndarray:
        discount = self.bond_price_batch(
            valuation_time,
            state,
            np.asarray([start_time, end_time], dtype=np.float64),
        )
        accrual = max(end_time - start_time, 1.0e-12)
        return np.nan_to_num((discount[..., 0] / discount[..., 1] - 1.0) / accrual)

    def annuity_batch(
        self,
        valuation_time: float,
        state: StateLike,
        swap: VanillaSwap,
    ) -> np.ndarray:
        payment_mask = swap.fixed_payment_times > valuation_time + 1.0e-12
        if not np.any(payment_mask):
            return np.zeros(state.batch_shape, dtype=np.float64)
        discount = self.bond_price_batch(
            valuation_time,
            state,
            swap.fixed_payment_times[payment_mask],
        )
        return discount @ swap.fixed_accruals[payment_mask]

    def swap_rate_batch(
        self,
        valuation_time: float,
        state: StateLike,
        swap: VanillaSwap,
    ) -> np.ndarray:
        payment_mask = swap.fixed_payment_times > valuation_time + 1.0e-12
        if not np.any(payment_mask):
            return np.zeros(state.batch_shape, dtype=np.float64)
        annuity = self.annuity_batch(valuation_time, state, swap)
        if np.allclose(annuity, 0.0):
            return np.zeros(state.batch_shape, dtype=np.float64)
        start_time = max(valuation_time, swap.effective_time)
        discount = self.bond_price_batch(
            valuation_time,
            state,
            np.asarray([start_time, swap.fixed_payment_times[payment_mask][-1]], dtype=np.float64),
        )
        return np.nan_to_num((discount[..., 0] - discount[..., 1]) / annuity)

    def value_analytic_batch(
        self,
        instrument: Instrument,
        valuation_time: float,
        state: StateLike,
    ) -> np.ndarray:
        if isinstance(instrument, VanillaSwap):
            annuity = self.annuity_batch(valuation_time, state, instrument)
            par_rate = self.swap_rate_batch(valuation_time, state, instrument)
            sign = 1.0 if instrument.payer else -1.0
            return instrument.notional * annuity * sign * (par_rate - instrument.fixed_rate)

        if isinstance(instrument, ZeroCouponBond):
            return instrument.value_batch(valuation_time, state, self)

        if isinstance(instrument, ZeroCouponBondOption):
            return instrument.value_batch(valuation_time, state, self)

        if isinstance(instrument, BermudanSwaption):
            raise NotImplementedError("Bermudan pricing is handled by the semi-static benchmark trainer.")

        raise NotImplementedError
