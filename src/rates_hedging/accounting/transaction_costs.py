from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class TransactionCostModel:
    """Base class for transaction cost models."""

    def cost_batch(self, trade_values: np.ndarray) -> np.ndarray:
        raise NotImplementedError


@dataclass(frozen=True)
class ProportionalTransactionCostModel(TransactionCostModel):
    """Transaction cost equal to a fixed rate times absolute traded notionals."""

    rate: float = 0.0

    def cost_batch(self, trade_values: np.ndarray) -> np.ndarray:
        return self.rate * np.abs(trade_values).sum(axis=1)
