from __future__ import annotations

from typing import Protocol

import numpy as np

from rates_hedging.core.market_state import MarketStateBatch


class Instrument(Protocol):
    """Vectorized instrument interface used by pricing and accounting."""

    instrument_id: str
    maturity_time: float

    def value_batch(
        self,
        valuation_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        """Return mark-to-market values of shape (n_paths,)."""

    def cashflow_batch(
        self,
        start_time: float,
        end_time: float,
        state_start: MarketStateBatch,
        state_end: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        """Return realized holder-perspective cashflows in (start_time, end_time]."""

    def settlement_value_batch(
        self,
        settlement_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        """Return target settlement values of shape (n_paths,)."""


from rates_hedging.models.inner.base import InnerPricingModel
