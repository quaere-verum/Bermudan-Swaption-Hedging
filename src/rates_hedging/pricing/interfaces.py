"""Pricing interfaces exposed through the new pricing package."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from rates_hedging.core.market_state import MarketScenarioBatch, MarketStateBatch
from rates_hedging.models.inner.base import BumpSpec, InnerPricingModel

StateLike = MarketStateBatch | MarketScenarioBatch


class BatchPricingModel(Protocol):
    """Protocol for models that value instruments over path batches."""

    name: str

    def value_batch(self, instrument, valuation_time: float, state: StateLike) -> np.ndarray:
        """Return pathwise values with shape matching the state's path batch."""


class RealizedPricingModel(BatchPricingModel, Protocol):
    """Protocol for mark-to-market pricing on realized outer paths."""


__all__ = [
    "BatchPricingModel",
    "BumpSpec",
    "InnerPricingModel",
    "RealizedPricingModel",
    "StateLike",
]
