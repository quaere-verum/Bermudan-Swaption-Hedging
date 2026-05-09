from __future__ import annotations

import numpy as np

from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.models.inner.base import InnerPricingModel


class DeterministicCurvePricingModel(InnerPricingModel):
    """Analytical single-curve pricing model for vanilla swaps."""

    name = "deterministic_curve"

    def value_analytic_batch(self, instrument, valuation_time, state):
        if isinstance(instrument, VanillaSwap):
            if valuation_time >= instrument.maturity_time - 1.0e-12:
                return np.zeros(state.batch_shape, dtype=np.float64)
            annuity = self.annuity_batch(valuation_time, state, instrument)
            par_rate = self.swap_rate_batch(valuation_time, state, instrument)
            sign = 1.0 if instrument.payer else -1.0
            return instrument.notional * annuity * sign * (par_rate - instrument.fixed_rate)
        raise NotImplementedError
