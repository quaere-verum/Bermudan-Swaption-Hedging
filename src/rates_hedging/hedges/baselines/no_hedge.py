from __future__ import annotations

import numpy as np

from rates_hedging.hedges.interfaces import BaseHedgeStrategy


class NoHedgeStrategy(BaseHedgeStrategy):
    name = "no_hedge"
    category = "baseline"

    def initialize_batch(self, target, hedge_instruments, state, inner_model) -> np.ndarray:
        del target, inner_model
        return np.zeros((state.n_paths, len(hedge_instruments)), dtype=np.float64)

    def rebalance_batch(
        self,
        time_idx,
        target,
        hedge_instruments,
        state,
        inner_model,
        current_positions,
    ) -> np.ndarray:
        del time_idx, target, inner_model, current_positions
        return np.zeros((state.n_paths, len(hedge_instruments)), dtype=np.float64)
