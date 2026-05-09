from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.instruments.swap import VanillaSwap


@dataclass(frozen=True)
class EuropeanSwaption:
    """Cash-settled European swaption on a vanilla swap."""

    instrument_id: str
    expiry_time: float
    underlying_swap: VanillaSwap
    option_type: Literal["payer", "receiver"]
    settlement: Literal["cash"] = "cash"

    @property
    def maturity_time(self) -> float:
        return self.expiry_time

    @property
    def tenor(self) -> float:
        return self.underlying_swap.maturity_time - self.expiry_time

    @property
    def strike(self) -> float:
        return self.underlying_swap.fixed_rate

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
        del state_start
        if start_time < self.expiry_time <= end_time + 1.0e-12:
            return self.settlement_value_batch(self.expiry_time, state_end, model)
        return np.zeros(state_end.batch_shape, dtype=np.float64)

    def settlement_value_batch(
        self,
        settlement_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        return model.swaption_intrinsic_value_batch(self, settlement_time, state)


from rates_hedging.models.inner.base import InnerPricingModel
