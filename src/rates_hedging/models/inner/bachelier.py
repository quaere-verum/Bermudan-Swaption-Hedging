from __future__ import annotations

import numpy as np
from scipy.stats import norm

from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.instruments.swaption import EuropeanSwaption
from rates_hedging.models.inner.deterministic_curve import DeterministicCurvePricingModel


class BachelierSwaptionCubePricingModel(DeterministicCurvePricingModel):
    """Analytical normal-volatility pricing model for swaps and European swaptions."""

    name = "bachelier_swaption_cube"

    def value_analytic_batch(self, instrument, valuation_time, state):
        if isinstance(instrument, VanillaSwap):
            return super().value_analytic_batch(instrument, valuation_time, state)

        if isinstance(instrument, EuropeanSwaption):
            if valuation_time > instrument.expiry_time + 1.0e-12:
                return np.zeros(state.batch_shape, dtype=np.float64)

            intrinsic = self.swaption_intrinsic_value_batch(instrument, valuation_time, state)
            tau = max(instrument.expiry_time - valuation_time, 0.0)
            if tau <= 1.0e-12:
                return intrinsic

            if state.swaption_cube is None:
                raise ValueError("Swaption pricing requires a swaption volatility cube in state.")

            annuity = self.annuity_batch(valuation_time, state, instrument.underlying_swap)
            if np.allclose(annuity, 0.0):
                return np.zeros(state.batch_shape, dtype=np.float64)

            forward = self.swap_rate_batch(valuation_time, state, instrument.underlying_swap)
            sigma = state.swaption_cube.normal_vol_batch(
                expiry=tau,
                tenor=instrument.tenor,
                strike=instrument.strike,
                batch_shape=state.batch_shape,
            )

            vol_time = sigma * np.sqrt(tau)
            safe = vol_time > 1.0e-12
            if not np.any(safe):
                return intrinsic

            d = np.zeros_like(forward)
            d[safe] = (forward[safe] - instrument.strike) / vol_time[safe]
            pdf = norm.pdf(d)
            cdf = norm.cdf(d)
            if instrument.option_type == "payer":
                option = (forward - instrument.strike) * cdf + vol_time * pdf
            else:
                option = (instrument.strike - forward) * norm.cdf(-d) + vol_time * pdf
            price = instrument.underlying_swap.notional * annuity * option
            price[~safe] = intrinsic[~safe]
            return np.maximum(price, 0.0)

        raise NotImplementedError
