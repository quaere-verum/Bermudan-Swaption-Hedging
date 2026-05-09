from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.instruments.swap import VanillaSwap


@dataclass(frozen=True)
class BermudanSwaption:
    """Bermudan swaption settling to the immediate swap value at exercise."""

    instrument_id: str
    exercise_times: np.ndarray
    underlying_swap: VanillaSwap
    option_type: Literal["payer", "receiver"]

    @property
    def maturity_time(self) -> float:
        return float(self.exercise_times[-1])

    def value_batch(
        self,
        valuation_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        return model.value_batch(self, valuation_time, state)

    def cashflow_batch(
        self,
        start_time: float,
        end_time: float,
        state_start: MarketStateBatch,
        state_end: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        del start_time, end_time, state_start, model
        return np.zeros(state_end.batch_shape, dtype=np.float64)

    def immediate_exercise_value_batch(
        self,
        valuation_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        annuity = model.annuity_batch(valuation_time, state, self.underlying_swap)
        forward_swap_rate = model.swap_rate_batch(valuation_time, state, self.underlying_swap)
        spread = forward_swap_rate - self.underlying_swap.fixed_rate
        if self.option_type == "payer":
            return self.underlying_swap.notional * annuity * spread
        return self.underlying_swap.notional * annuity * (-spread)

    def settlement_value_batch(
        self,
        settlement_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        return np.maximum(self.immediate_exercise_value_batch(settlement_time, state, model), 0.0)


from rates_hedging.models.inner.base import InnerPricingModel
