from __future__ import annotations

from typing import TYPE_CHECKING, Mapping

import numpy as np

from rates_hedging.core.curves import (
    discount_factors_batch,
    forward_rates_from_discount_factors,
    par_swap_rate_batch,
    swap_annuity_batch,
)
from rates_hedging.core.market_state import MarketScenarioBatch, MarketStateBatch
from rates_hedging.models.inner.bumping import BumpSpec, CalibratedInnerMarket, normalize_bumping_config

if TYPE_CHECKING:
    from rates_hedging.instruments.base import Instrument
    from rates_hedging.instruments.swap import VanillaSwap
    from rates_hedging.instruments.swaption import EuropeanSwaption


StateLike = MarketStateBatch | MarketScenarioBatch


class InnerPricingModel:
    """Base class for Phase 1 inner pricing models."""

    name = "inner_base"

    def __init__(
        self,
        *,
        pricing_priority: tuple[str, ...] = ("analytical", "tree", "monte_carlo"),
        allow_monte_carlo_fallback: bool = False,
        bumping_config: Mapping[str, object] | None = None,
    ) -> None:
        self.pricing_priority = pricing_priority
        self.allow_monte_carlo_fallback = allow_monte_carlo_fallback
        self.bumping_config = normalize_bumping_config(bumping_config)

    def calibrate_market(self, state: MarketStateBatch) -> CalibratedInnerMarket:
        return CalibratedInnerMarket(self, state)

    def required_scenario_families(self, instrument: Instrument) -> tuple[str, ...]:
        from rates_hedging.instruments.bermudan import BermudanSwaption
        from rates_hedging.instruments.bond import ZeroCouponBond, ZeroCouponBondOption
        from rates_hedging.instruments.swap import VanillaSwap
        from rates_hedging.instruments.swaption import EuropeanSwaption

        if isinstance(instrument, (VanillaSwap, ZeroCouponBond, ZeroCouponBondOption)):
            return ("base", "rates")
        if isinstance(instrument, EuropeanSwaption):
            return ("base", "rates", "vols")
        if isinstance(instrument, BermudanSwaption):
            return ("base",)
        return ("base",)

    def value_scenarios_batch(
        self,
        instrument: Instrument,
        valuation_time: float,
        scenario_group,
        path_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        scenario_state = scenario_group.state if path_indices is None else scenario_group.state.take_paths(path_indices)
        return self.value_batch(instrument, valuation_time, scenario_state)

    def value_batch(
        self,
        instrument: Instrument,
        valuation_time: float,
        state: StateLike,
    ) -> np.ndarray:
        for method in self.pricing_priority:
            if method == "analytical":
                try:
                    return self.value_analytic_batch(instrument, valuation_time, state)
                except NotImplementedError:
                    pass
            elif method == "tree":
                try:
                    return self.value_tree_batch(instrument, valuation_time, state)
                except NotImplementedError:
                    pass
            elif method == "monte_carlo" and self.allow_monte_carlo_fallback:
                return self.value_monte_carlo_batch(instrument, valuation_time, state)
        raise NotImplementedError(
            f"{self.__class__.__name__} cannot price instrument {type(instrument).__name__}."
        )

    def value_analytic_batch(
        self,
        instrument: Instrument,
        valuation_time: float,
        state: StateLike,
    ) -> np.ndarray:
        raise NotImplementedError

    def value_tree_batch(
        self,
        instrument: Instrument,
        valuation_time: float,
        state: StateLike,
    ) -> np.ndarray:
        del instrument, valuation_time, state
        raise NotImplementedError("Tree pricing is reserved for later phases.")

    def value_monte_carlo_batch(
        self,
        instrument: Instrument,
        valuation_time: float,
        state: StateLike,
    ) -> np.ndarray:
        del instrument, valuation_time, state
        raise NotImplementedError("Monte Carlo pricing is not supported in Phase 1.")

    def simulate_conditional_paths(
        self,
        state: MarketStateBatch,
        *,
        horizon_times: np.ndarray,
        n_paths: int,
    ) -> None:
        """
        Placeholder for future inner simulation used by semi-static benchmark strategies.

        The paper benchmark can later implement this on a trainable affine inner model while
        reusing the same outer accounting and deployment runner.
        """

        del state, horizon_times, n_paths
        raise NotImplementedError("Conditional inner simulation is not implemented in Phase 1.")

    def discount_factors_batch(
        self,
        valuation_time: float,
        state: StateLike,
        maturity_times: np.ndarray,
    ) -> np.ndarray:
        tenors = np.maximum(np.asarray(maturity_times, dtype=np.float64) - valuation_time, 0.0)
        return discount_factors_batch(state.zero_rates, state.curve_node_times, tenors)

    def forward_rate_batch(
        self,
        valuation_time: float,
        state: StateLike,
        start_time: float,
        end_time: float,
    ) -> np.ndarray:
        df = self.discount_factors_batch(
            valuation_time,
            state,
            np.asarray([start_time, end_time], dtype=np.float64),
        )
        accrual = max(end_time - start_time, 1.0e-12)
        return forward_rates_from_discount_factors(df[..., 0], df[..., 1], accrual)

    def annuity_batch(
        self,
        valuation_time: float,
        state: StateLike,
        swap: VanillaSwap,
    ) -> np.ndarray:
        payment_mask = swap.fixed_payment_times > valuation_time + 1.0e-12
        if not np.any(payment_mask):
            return np.zeros(state.batch_shape, dtype=np.float64)
        discount = self.discount_factors_batch(
            valuation_time,
            state,
            swap.fixed_payment_times[payment_mask],
        )
        return swap_annuity_batch(discount, swap.fixed_accruals[payment_mask])

    def swap_rate_batch(
        self,
        valuation_time: float,
        state: StateLike,
        swap: VanillaSwap,
    ) -> np.ndarray:
        remaining_payments = swap.fixed_payment_times > valuation_time + 1.0e-12
        if not np.any(remaining_payments):
            return np.zeros(state.batch_shape, dtype=np.float64)

        future_payment_times = swap.fixed_payment_times[remaining_payments]
        annuity = self.annuity_batch(valuation_time, state, swap)
        if np.allclose(annuity, 0.0):
            return np.zeros(state.batch_shape, dtype=np.float64)

        start_time = max(valuation_time, swap.effective_time)
        discount = self.discount_factors_batch(
            valuation_time,
            state,
            np.asarray([start_time, future_payment_times[-1]], dtype=np.float64),
        )
        return par_swap_rate_batch(discount[..., 0], discount[..., 1], annuity)

    def bump_state(self, state: MarketStateBatch, bump_spec: BumpSpec) -> MarketStateBatch:
        if bump_spec.kind != "parallel_zero_rate":
            raise ValueError(f"Unsupported bump kind: {bump_spec.kind}")
        return state.with_zero_rates(state.zero_rates + bump_spec.size)

    def swaption_intrinsic_value_batch(
        self,
        swaption: EuropeanSwaption,
        valuation_time: float,
        state: StateLike,
    ) -> np.ndarray:
        forward = self.swap_rate_batch(valuation_time, state, swaption.underlying_swap)
        annuity = self.annuity_batch(valuation_time, state, swaption.underlying_swap)
        delta = forward - swaption.strike
        signed = delta if swaption.option_type == "payer" else -delta
        return swaption.underlying_swap.notional * annuity * np.maximum(signed, 0.0)
