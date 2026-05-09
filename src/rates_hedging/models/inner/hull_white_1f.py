from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import norm

from rates_hedging.core.arrays import flatten_leading_dims
from rates_hedging.core.curves import par_swap_rate_batch, swap_annuity_batch
from rates_hedging.core.market_state import MarketScenarioBatch, MarketStateBatch
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.instruments.swaption import EuropeanSwaption
from rates_hedging.markets.adapters.hw1f import require_hull_white_state
from rates_hedging.models.inner.affine_gaussian import AffineGaussianInnerModel, CalibrationCurveBatch
from rates_hedging.models.inner.trees.hull_white_1f import (
    HullWhiteTreeConfig,
    HullWhiteTrinomialTree,
    build_event_grid,
)

StateLike = MarketStateBatch | MarketScenarioBatch


class HullWhite1FInnerModel(AffineGaussianInnerModel):
    """Analytical Hull-White one-factor model for bonds, options, swaps, and Bermudan trees."""

    name = "hull_white_1f"

    def __init__(
        self,
        *,
        mean_reversion: float,
        volatility: float,
        initial_curve_node_times: np.ndarray,
        initial_zero_rates: np.ndarray,
        pricing_priority: tuple[str, ...] = ("analytical", "tree", "monte_carlo"),
        allow_monte_carlo_fallback: bool = False,
        bumping_config: dict[str, Any] | None = None,
        tree_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            initial_curve_node_times=np.asarray(initial_curve_node_times, dtype=np.float64),
            initial_zero_rates=np.asarray(initial_zero_rates, dtype=np.float64),
            pricing_priority=pricing_priority,
            allow_monte_carlo_fallback=allow_monte_carlo_fallback,
            bumping_config=bumping_config,
        )
        self.mean_reversion = float(mean_reversion)
        self.volatility = float(volatility)
        self.tree_config = HullWhiteTreeConfig.from_config(tree_config)
        self._tree_cache: dict[tuple, HullWhiteTrinomialTree] = {}
        self._jamshidian_root_cache: dict[tuple, np.ndarray] = {}

    @property
    def n_factors(self) -> int:
        return 1

    @property
    def model_params(self) -> dict[str, float | list[float] | dict[str, Any]]:
        return {
            "mean_reversion": self.mean_reversion,
            "volatility": self.volatility,
            "initial_curve_node_times": self.initial_curve_node_times.tolist(),
            "initial_zero_rates": self.initial_zero_rates.tolist(),
            "tree": {
                "enabled": self.tree_config.enabled,
                "substeps_between_events": self.tree_config.substeps_between_events,
                "max_stddevs": self.tree_config.max_stddevs,
                "max_nodes_per_time": self.tree_config.max_nodes_per_time,
                "cache_enabled": self.tree_config.cache_enabled,
            },
        }

    def _b(self, valuation_time: float, maturity_times: np.ndarray) -> np.ndarray:
        delta = np.maximum(np.asarray(maturity_times, dtype=np.float64) - valuation_time, 0.0)
        a = self.mean_reversion
        if abs(a) < 1.0e-12:
            return delta
        return (1.0 - np.exp(-a * delta)) / a

    def _alpha(self, time: float) -> float:
        a = self.mean_reversion
        sigma = self.volatility
        if abs(a) < 1.0e-12:
            return self.initial_forward(time)
        adjustment = sigma**2 / (2.0 * a**2) * (1.0 - math.exp(-a * time)) ** 2
        return self.initial_forward(time) + adjustment

    def _local_alpha_from_curve(
        self,
        curve_node_times: np.ndarray,
        curve_zero_rates: np.ndarray,
        local_time: float,
    ) -> np.ndarray:
        a = self.mean_reversion
        sigma = self.volatility
        forward = self.local_curve_forward_batch(curve_node_times, curve_zero_rates, local_time)
        if abs(a) < 1.0e-12:
            return forward
        adjustment = sigma**2 / (2.0 * a**2) * (1.0 - math.exp(-a * local_time)) ** 2
        return forward + adjustment

    def short_rate_from_factors(self, valuation_time: float, factor_values: np.ndarray) -> np.ndarray:
        factors = np.asarray(factor_values, dtype=np.float64)
        if factors.ndim == 1:
            factors = factors[:, None]
        return factors[..., 0] + self._alpha(valuation_time)

    def _model_implied_bond_prices_from_x(
        self,
        valuation_time: float,
        x_values: np.ndarray,
        maturity_times: np.ndarray,
    ) -> np.ndarray:
        x = np.asarray(x_values, dtype=np.float64)
        maturity = np.asarray(maturity_times, dtype=np.float64)
        batch_shape = x.shape
        prices = np.empty(batch_shape + (maturity.shape[0],), dtype=np.float64)
        alive = maturity > valuation_time + 1.0e-12
        prices[..., ~alive] = 1.0
        if np.any(alive):
            b = self._b(valuation_time, maturity[alive])
            p0_t = float(np.asarray(self.initial_discount(valuation_time)).reshape(-1)[0])
            p0_T = np.asarray(self.initial_discount(maturity[alive]), dtype=np.float64)
            sigma_term = (
                self.volatility**2
                * (1.0 - math.exp(-2.0 * self.mean_reversion * valuation_time))
                / (4.0 * self.mean_reversion)
                * b**2
            )
            alpha_t = self._alpha(valuation_time)
            a_term = (p0_T / p0_t) * np.exp(b * (self.initial_forward(valuation_time) - alpha_t) - sigma_term)
            reshape_tail = (1,) * len(batch_shape) + (a_term.shape[0],)
            prices[..., alive] = a_term.reshape(reshape_tail) * np.exp(-x[..., None] * b.reshape(reshape_tail))
        return prices

    def model_implied_bond_prices_from_factors(
        self,
        valuation_time: float,
        factor_values: np.ndarray,
        maturity_times: np.ndarray,
    ) -> np.ndarray:
        factors = np.asarray(factor_values, dtype=np.float64)
        if factors.ndim == 1:
            factors = factors[:, None]
        return self._model_implied_bond_prices_from_x(valuation_time, factors[..., 0], maturity_times)

    def _bond_prices_from_local_curve(
        self,
        local_time: float,
        factor_values: np.ndarray,
        maturity_tenors: np.ndarray,
        curve_node_times: np.ndarray,
        curve_zero_rates: np.ndarray,
    ) -> np.ndarray:
        x = np.asarray(factor_values, dtype=np.float64)
        maturity = np.asarray(maturity_tenors, dtype=np.float64)
        batch_shape = x.shape
        prices = np.empty(batch_shape + (maturity.shape[0],), dtype=np.float64)
        alive = maturity > local_time + 1.0e-12
        prices[..., ~alive] = 1.0
        if np.any(alive):
            b = self._b(local_time, maturity[alive])
            p0_t = self.local_curve_discount_factors_batch(curve_node_times, curve_zero_rates, np.asarray([local_time]))[
                ...,
                0,
            ]
            p0_T = self.local_curve_discount_factors_batch(curve_node_times, curve_zero_rates, maturity[alive])
            sigma_term = (
                self.volatility**2
                * (1.0 - math.exp(-2.0 * self.mean_reversion * local_time))
                / (4.0 * self.mean_reversion)
                * b**2
            )
            alpha_t = self._local_alpha_from_curve(curve_node_times, curve_zero_rates, local_time)
            forward_t = self.local_curve_forward_batch(curve_node_times, curve_zero_rates, local_time)
            a_term = (p0_T / p0_t[..., None]) * np.exp(
                (forward_t - alpha_t)[..., None] * b[None, :] - sigma_term[None, :]
            )
            while a_term.ndim < x.ndim + 1:
                a_term = np.expand_dims(a_term, axis=-2)
            prices[..., alive] = a_term * np.exp(-x[..., None] * b.reshape((1,) * x.ndim + (b.shape[0],)))
        return prices

    def _bond_prices_from_factor_grid(
        self,
        local_time: float,
        factor_grid: np.ndarray,
        maturity_tenors: np.ndarray,
        curve_node_times: np.ndarray,
        curve_zero_rates: np.ndarray,
    ) -> np.ndarray:
        return self._bond_prices_from_local_curve(
            local_time,
            np.asarray(factor_grid, dtype=np.float64),
            maturity_tenors,
            curve_node_times,
            curve_zero_rates,
        )

    def _swap_value_from_factor_grid(
        self,
        local_time: float,
        factor_grid: np.ndarray,
        swap,
        curve_node_times: np.ndarray,
        curve_zero_rates: np.ndarray,
        valuation_origin: float,
    ) -> np.ndarray:
        payment_tenors = swap.fixed_payment_times - valuation_origin
        payment_mask = payment_tenors > local_time + 1.0e-12
        if not np.any(payment_mask):
            return np.zeros(np.asarray(factor_grid, dtype=np.float64).shape, dtype=np.float64)

        factor_values = np.asarray(factor_grid, dtype=np.float64)
        payment_times = payment_tenors[payment_mask]
        discount = self._bond_prices_from_factor_grid(
            local_time,
            factor_values,
            payment_times,
            curve_node_times,
            curve_zero_rates,
        )
        annuity = swap_annuity_batch(discount, swap.fixed_accruals[payment_mask])
        start_time = max(local_time, swap.effective_time - valuation_origin)
        start_end = self._bond_prices_from_factor_grid(
            local_time,
            factor_values,
            np.asarray([start_time, payment_times[-1]], dtype=np.float64),
            curve_node_times,
            curve_zero_rates,
        )
        par_rate = par_swap_rate_batch(start_end[..., 0], start_end[..., 1], annuity)
        sign = 1.0 if swap.payer else -1.0
        return swap.notional * annuity * sign * (par_rate - swap.fixed_rate)

    def _swaption_exercise_value_from_factor_grid(
        self,
        local_time: float,
        factor_grid: np.ndarray,
        swap,
        option_type: str,
        curve_node_times: np.ndarray,
        curve_zero_rates: np.ndarray,
        valuation_origin: float,
    ) -> np.ndarray:
        payment_tenors = swap.fixed_payment_times - valuation_origin
        payment_mask = payment_tenors > local_time + 1.0e-12
        if not np.any(payment_mask):
            return np.zeros(np.asarray(factor_grid, dtype=np.float64).shape, dtype=np.float64)
        factor_values = np.asarray(factor_grid, dtype=np.float64)
        payment_times = payment_tenors[payment_mask]
        discount = self._bond_prices_from_factor_grid(
            local_time,
            factor_values,
            payment_times,
            curve_node_times,
            curve_zero_rates,
        )
        annuity = swap_annuity_batch(discount, swap.fixed_accruals[payment_mask])
        start_time = max(local_time, swap.effective_time - valuation_origin)
        start_end = self._bond_prices_from_factor_grid(
            local_time,
            factor_values,
            np.asarray([start_time, payment_times[-1]], dtype=np.float64),
            curve_node_times,
            curve_zero_rates,
        )
        par_rate = par_swap_rate_batch(start_end[..., 0], start_end[..., 1], annuity)
        spread = par_rate - swap.fixed_rate
        if option_type == "payer":
            return swap.notional * annuity * spread
        return swap.notional * annuity * (-spread)

    def bond_price_batch(
        self,
        valuation_time: float,
        state: StateLike,
        maturity_times: np.ndarray,
    ) -> np.ndarray:
        tenors = np.maximum(np.asarray(maturity_times, dtype=np.float64) - valuation_time, 0.0)
        return self.calibration_discount_factors_batch(state, tenors)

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
        if valuation_time >= expiry_time - 1.0e-12:
            underlying = self.bond_price_batch(
                expiry_time,
                state,
                np.asarray([bond_maturity], dtype=np.float64),
            )[..., 0]
            if option_type == "call":
                return np.maximum(underlying - strike, 0.0)
            return np.maximum(strike - underlying, 0.0)

        tenors = np.asarray([expiry_time - valuation_time, bond_maturity - valuation_time], dtype=np.float64)
        discount = self.calibration_discount_factors_batch(state, tenors)
        p_t_expiry = discount[..., 0]
        p_t_bond = discount[..., 1]

        a = self.mean_reversion
        sigma = self.volatility
        if abs(a) < 1.0e-12:
            bond_vol = sigma * max(bond_maturity - expiry_time, 0.0) * math.sqrt(max(expiry_time - valuation_time, 0.0))
        else:
            bond_vol = (
                sigma
                * math.sqrt((1.0 - math.exp(-2.0 * a * (expiry_time - valuation_time))) / (2.0 * a))
                * float(self._b(expiry_time, np.asarray([bond_maturity], dtype=np.float64))[0])
            )

        if bond_vol <= 1.0e-12:
            if option_type == "call":
                return np.maximum(p_t_bond - strike * p_t_expiry, 0.0)
            return np.maximum(strike * p_t_expiry - p_t_bond, 0.0)

        h = np.log(np.maximum(p_t_bond, 1.0e-14) / np.maximum(strike * p_t_expiry, 1.0e-14))
        h = h / bond_vol + 0.5 * bond_vol
        call_price = p_t_bond * norm.cdf(h) - strike * p_t_expiry * norm.cdf(h - bond_vol)
        if option_type == "call":
            return np.maximum(call_price, 0.0)
        return np.maximum(call_price - p_t_bond + strike * p_t_expiry, 0.0)

    def conditional_factor_moments_batch(
        self,
        valuation_time: float,
        state: StateLike,
        horizon_time: float,
        measure_bond_maturity: float | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        factors = require_hull_white_state(state).factor_values
        delta = max(horizon_time - valuation_time, 0.0)
        decay = math.exp(-self.mean_reversion * delta)
        variance = (
            self.volatility**2
            * (1.0 - math.exp(-2.0 * self.mean_reversion * delta))
            / (2.0 * self.mean_reversion)
        )
        mean = factors[..., 0] * decay
        if measure_bond_maturity is not None and horizon_time > valuation_time + 1.0e-12:
            a = self.mean_reversion
            shift = self.volatility**2 / a**2 * (1.0 - math.exp(-a * delta))
            shift -= 0.5 * self.volatility**2 / a**2 * math.exp(-a * (measure_bond_maturity - horizon_time)) * (
                1.0 - math.exp(-2.0 * a * delta)
            )
            mean = mean - shift
        covariance = np.full(mean.shape + (1, 1), variance, dtype=np.float64)
        return mean[..., None], covariance

    def simulate_monitor_factor_paths(
        self,
        state: MarketStateBatch,
        *,
        horizon_times: np.ndarray,
        n_paths: int,
        seed: int,
    ) -> np.ndarray:
        anchor = require_hull_white_state(state).factor_values
        times = np.asarray(horizon_times, dtype=np.float64)
        rng = np.random.default_rng(seed)
        simulated = np.zeros((state.n_paths, n_paths, times.shape[0], 1), dtype=np.float64)
        current = np.broadcast_to(anchor[:, None, 0:1], (state.n_paths, n_paths, 1)).copy()
        last_time = state.time
        for time_idx, time in enumerate(times):
            delta = max(float(time - last_time), 0.0)
            decay = math.exp(-self.mean_reversion * delta)
            variance = (
                self.volatility**2
                * (1.0 - math.exp(-2.0 * self.mean_reversion * delta))
                / (2.0 * self.mean_reversion)
            )
            shocks = rng.standard_normal((state.n_paths, n_paths, 1))
            current = current * decay + math.sqrt(max(variance, 0.0)) * shocks
            simulated[:, :, time_idx, :] = current
            last_time = float(time)
        return simulated

    def _jamshidian_coefficients(self, swaption: EuropeanSwaption) -> tuple[np.ndarray, np.ndarray]:
        if not np.isclose(swaption.expiry_time, swaption.underlying_swap.effective_time, atol=1.0e-10):
            raise NotImplementedError("Jamshidian European pricing currently requires swap effective time = option expiry.")
        swap = swaption.underlying_swap
        payment_times = swap.fixed_payment_times[swap.fixed_payment_times > swaption.expiry_time + 1.0e-12]
        if payment_times.size == 0:
            raise ValueError("Swaption underlying has no payments after expiry.")
        coefficients = swap.fixed_rate * swap.fixed_accruals[swap.fixed_payment_times > swaption.expiry_time + 1.0e-12]
        coefficients = coefficients.astype(np.float64)
        coefficients[-1] += 1.0
        return payment_times, coefficients

    def _jamshidian_root_batch(
        self,
        *,
        expiry_tenor: float,
        payment_tenors: np.ndarray,
        coefficients: np.ndarray,
        curve_node_times: np.ndarray,
        curve_zero_rates: np.ndarray,
    ) -> np.ndarray:
        curve_array = np.asarray(curve_zero_rates, dtype=np.float64)
        flat_curves, leading_shape = flatten_leading_dims(curve_array, name="curve_zero_rates")
        key = None
        if flat_curves.shape[0] == 1:
            key = (
                float(expiry_tenor),
                tuple(np.round(payment_tenors, 12).tolist()),
                tuple(np.round(coefficients, 12).tolist()),
                tuple(np.round(curve_node_times, 12).tolist()),
                tuple(np.round(flat_curves[0], 10).tolist()),
            )
            cached = self._jamshidian_root_cache.get(key)
            if cached is not None:
                return cached.reshape(leading_shape)

        lower = np.full(flat_curves.shape[0], -1.0, dtype=np.float64)
        upper = np.full(flat_curves.shape[0], 1.0, dtype=np.float64)

        def objective(x_values: np.ndarray) -> np.ndarray:
            prices = self._bond_prices_from_local_curve(
                expiry_tenor,
                x_values,
                payment_tenors,
                curve_node_times,
                flat_curves,
            )
            return 1.0 - np.sum(coefficients[None, :] * prices, axis=1)

        value_lower = objective(lower)
        value_upper = objective(upper)
        need_expand = value_lower * value_upper > 0.0
        while np.any(need_expand):
            lower[need_expand] *= 2.0
            upper[need_expand] *= 2.0
            value_lower = objective(lower)
            value_upper = objective(upper)
            if np.any(np.abs(lower[need_expand]) > 64.0):
                raise RuntimeError("Failed to bracket Jamshidian root for European swaption.")
            need_expand = value_lower * value_upper > 0.0

        for _ in range(64):
            mid = 0.5 * (lower + upper)
            value_mid = objective(mid)
            same_sign = value_lower * value_mid > 0.0
            lower[same_sign] = mid[same_sign]
            value_lower[same_sign] = value_mid[same_sign]
            upper[~same_sign] = mid[~same_sign]
            if np.max(np.abs(upper - lower)) < 1.0e-10:
                break

        roots = 0.5 * (lower + upper)
        if key is not None:
            self._jamshidian_root_cache[key] = roots.copy()
        return roots.reshape(leading_shape)

    def _analytic_european_swaption_value_batch(
        self,
        swaption: EuropeanSwaption,
        valuation_time: float,
        state: StateLike,
    ) -> np.ndarray:
        if valuation_time > swaption.expiry_time + 1.0e-12:
            return np.zeros(state.batch_shape, dtype=np.float64)

        intrinsic = self.swaption_intrinsic_value_batch(swaption, valuation_time, state)
        tau = max(swaption.expiry_time - valuation_time, 0.0)
        if tau <= 1.0e-12:
            return intrinsic

        payment_times, coefficients = self._jamshidian_coefficients(swaption)
        payment_tenors = payment_times - valuation_time
        expiry_tenor = swaption.expiry_time - valuation_time
        curve_node_times = self.calibration_curve_node_times(state)
        curve_zero_rates = self.calibration_zero_rates(state)
        x_star = self._jamshidian_root_batch(
            expiry_tenor=expiry_tenor,
            payment_tenors=payment_tenors,
            coefficients=coefficients,
            curve_node_times=curve_node_times,
            curve_zero_rates=curve_zero_rates,
        )
        strikes = self._bond_prices_from_local_curve(
            expiry_tenor,
            x_star,
            payment_tenors,
            curve_node_times,
            curve_zero_rates,
        )
        option_type = "put" if swaption.option_type == "payer" else "call"
        values = np.zeros(state.batch_shape, dtype=np.float64)
        for payment_index, (maturity_time, coefficient) in enumerate(zip(payment_times, coefficients, strict=True)):
            component = self.bond_option_price_batch(
                valuation_time,
                state,
                expiry_time=swaption.expiry_time,
                bond_maturity=float(maturity_time),
                strike=np.asarray(strikes[..., payment_index], dtype=np.float64),
                option_type=option_type,
            )
            values += coefficient * component
        return np.maximum(swaption.underlying_swap.notional * values, 0.0)

    def _tree_event_times(self, valuation_time: float, instrument) -> np.ndarray:
        if isinstance(instrument, BermudanSwaption):
            pricing_horizon = float(instrument.exercise_times[-1])
            exercise_times = instrument.exercise_times[instrument.exercise_times >= valuation_time - 1.0e-12]
            payment_times = instrument.underlying_swap.fixed_payment_times
            reset_times = instrument.underlying_swap.float_reset_times
            relevant = np.concatenate([exercise_times, payment_times, reset_times])
            return relevant[relevant <= pricing_horizon + 1.0e-12]
        if isinstance(instrument, EuropeanSwaption):
            pricing_horizon = float(instrument.expiry_time)
            payment_times = instrument.underlying_swap.fixed_payment_times
            reset_times = instrument.underlying_swap.float_reset_times
            relevant = np.concatenate([np.asarray([pricing_horizon]), payment_times, reset_times])
            return relevant[relevant <= pricing_horizon + 1.0e-12]
        raise NotImplementedError(f"Tree event grid not implemented for {type(instrument).__name__}.")

    def _tree_cache_key(
        self,
        valuation_time: float,
        instrument,
        tree_config: HullWhiteTreeConfig,
        sigma_by_step: np.ndarray,
    ) -> tuple:
        if isinstance(instrument, BermudanSwaption):
            event_times = tuple(np.round(self._tree_event_times(valuation_time, instrument), 12).tolist())
            exercise_times = tuple(np.round(instrument.exercise_times, 12).tolist())
            underlying_key = (
                float(instrument.underlying_swap.effective_time),
                float(instrument.underlying_swap.maturity_time),
                float(instrument.underlying_swap.fixed_rate),
                tuple(np.round(instrument.underlying_swap.fixed_payment_times, 12).tolist()),
            )
            kind = "bermudan"
        elif isinstance(instrument, EuropeanSwaption):
            event_times = tuple(np.round(self._tree_event_times(valuation_time, instrument), 12).tolist())
            exercise_times = (float(instrument.expiry_time),)
            underlying_key = (
                float(instrument.underlying_swap.effective_time),
                float(instrument.underlying_swap.maturity_time),
                float(instrument.underlying_swap.fixed_rate),
                tuple(np.round(instrument.underlying_swap.fixed_payment_times, 12).tolist()),
            )
            kind = "european"
        else:
            raise NotImplementedError(f"Tree cache key not implemented for {type(instrument).__name__}.")

        return (
            kind,
            float(valuation_time),
            float(self.mean_reversion),
            float(self.volatility),
            event_times,
            exercise_times,
            underlying_key,
            tuple(np.round(np.asarray(sigma_by_step, dtype=np.float64), 12).tolist()),
            int(tree_config.substeps_between_events),
            float(tree_config.max_stddevs),
            int(tree_config.max_nodes_per_time),
        )

    def _get_or_build_tree(
        self,
        valuation_time: float,
        instrument,
        tree_config: HullWhiteTreeConfig,
        sigma_by_step: np.ndarray,
    ) -> HullWhiteTrinomialTree:
        key = self._tree_cache_key(valuation_time, instrument, tree_config, sigma_by_step)
        if tree_config.cache_enabled and key in self._tree_cache:
            return self._tree_cache[key]

        if isinstance(instrument, BermudanSwaption):
            pricing_horizon = float(instrument.exercise_times[-1])
        elif isinstance(instrument, EuropeanSwaption):
            pricing_horizon = float(instrument.expiry_time)
        else:
            raise NotImplementedError(f"Tree building not implemented for {type(instrument).__name__}.")

        grid = build_event_grid(
            valuation_time=valuation_time,
            pricing_horizon=pricing_horizon,
            instrument_event_times=self._tree_event_times(valuation_time, instrument),
            substeps_between_events=tree_config.substeps_between_events,
        )
        tree = HullWhiteTrinomialTree(
            mean_reversion=self.mean_reversion,
            volatility=self.volatility,
            valuation_time=valuation_time,
            grid=grid,
            config=tree_config,
            sigma_by_step=sigma_by_step,
        )
        if tree_config.cache_enabled:
            self._tree_cache[key] = tree
        return tree

    def _tree_sigma_by_step(self, grid_times: np.ndarray) -> np.ndarray:
        return np.full(max(len(grid_times) - 1, 0), self.volatility, dtype=np.float64)

    def _alpha_by_state_time(
        self,
        calibration_curve: CalibrationCurveBatch,
        tree_times: np.ndarray,
        valuation_time: float,
    ) -> np.ndarray:
        local_times = np.maximum(np.asarray(tree_times, dtype=np.float64) - valuation_time, 0.0)
        columns = [
            self._local_alpha_from_curve(
                calibration_curve.node_times,
                calibration_curve.zero_rates,
                float(local_time),
            )
            for local_time in local_times
        ]
        return np.stack(columns, axis=-1)

    def _tree_swaption_price_batch(
        self,
        swaption_like,
        valuation_time: float,
        state: StateLike,
        *,
        exercise_times: np.ndarray,
        option_type: str,
        tree_config: HullWhiteTreeConfig | None = None,
    ) -> np.ndarray:
        config = self.tree_config if tree_config is None else tree_config
        if not config.enabled:
            raise ValueError("Hull-White tree pricing is disabled in tree_config.")

        calibration_curve, leading_shape = self.calibration_curve_batch(state).flatten()
        dummy_grid = build_event_grid(
            valuation_time=valuation_time,
            pricing_horizon=float(exercise_times[-1]),
            instrument_event_times=self._tree_event_times(valuation_time, swaption_like),
            substeps_between_events=config.substeps_between_events,
        )
        sigma_by_step = self._tree_sigma_by_step(dummy_grid.times)
        tree = self._get_or_build_tree(valuation_time, swaption_like, config, sigma_by_step)

        node_counts = tree.node_counts
        if node_counts is None:
            raise ValueError("Tree has not been built.")
        max_nodes = int(node_counts.max())
        n_states = calibration_curve.zero_rates.shape[0]
        exercise_values = np.zeros((tree.grid.times.shape[0], n_states, max_nodes), dtype=np.float64)
        exercise_indices = {tree.grid.time_index(float(exercise_time)) for exercise_time in exercise_times}
        root_factors = np.zeros(n_states, dtype=np.float64)

        for time_index in exercise_indices:
            node_count = int(node_counts[time_index])
            factor_grid = tree.factor_nodes_batch(root_factors=root_factors, time_index=time_index)
            values = self._swaption_exercise_value_from_factor_grid(
                float(tree.grid.times[time_index] - valuation_time),
                factor_grid,
                swaption_like.underlying_swap,
                option_type,
                calibration_curve.node_times,
                calibration_curve.zero_rates,
                valuation_time,
            )
            exercise_values[time_index, :, :node_count] = values

        alpha_by_state_time = self._alpha_by_state_time(calibration_curve, tree.grid.times, valuation_time)
        prices = tree.backward_induction_batch(
            root_factors=root_factors,
            exercise_values=exercise_values,
            exercise_indices=exercise_indices,
            alpha_by_state_time=alpha_by_state_time,
        )
        return prices.reshape(leading_shape)

    def bermudan_tree_price_batch(
        self,
        instrument: BermudanSwaption,
        valuation_time: float,
        state: StateLike,
        tree_config: dict[str, Any] | HullWhiteTreeConfig | None = None,
    ) -> np.ndarray:
        config = tree_config
        if isinstance(tree_config, dict):
            config = HullWhiteTreeConfig.from_config(tree_config)
        return self._tree_swaption_price_batch(
            instrument,
            valuation_time,
            state,
            exercise_times=instrument.exercise_times[instrument.exercise_times >= valuation_time - 1.0e-12],
            option_type=instrument.option_type,
            tree_config=config,
        )

    def value_tree_batch(self, instrument, valuation_time, state):
        if isinstance(instrument, BermudanSwaption):
            return self.bermudan_tree_price_batch(instrument, valuation_time, state)
        if isinstance(instrument, EuropeanSwaption):
            return self._tree_swaption_price_batch(
                instrument,
                valuation_time,
                state,
                exercise_times=np.asarray([instrument.expiry_time], dtype=np.float64),
                option_type=instrument.option_type,
            )
        raise NotImplementedError

    def value_analytic_batch(self, instrument, valuation_time, state):  # type: ignore[override]
        if isinstance(instrument, EuropeanSwaption):
            return self._analytic_european_swaption_value_batch(instrument, valuation_time, state)
        return super().value_analytic_batch(instrument, valuation_time, state)
