"""Simulation accounting helpers and vectorized accounting re-exports."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from rates_hedging.accounting.engine import *  # noqa: F403
from rates_hedging.accounting.engine import portfolio_wealth
from rates_hedging.accounting.transaction_costs import *  # noqa: F403


def position_frame(
    *,
    time_idx: int,
    state,
    hedge_instruments,
    accounting,
    hedge_values: np.ndarray,
    target_values: np.ndarray | None,
    target_settlement_value: np.ndarray,
    target_settlement_applied_mask: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    exercise_mask: np.ndarray | None = None,
    exercised: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build a sparse pathwise accounting snapshot for reporting."""

    wealth_before = portfolio_wealth(accounting.cash, accounting.positions, hedge_values)
    if target_settlement_applied_mask is None:
        wealth_after = wealth_before - target_settlement_value
    else:
        wealth_after = wealth_before - target_settlement_value * (~target_settlement_applied_mask).astype(np.float64)
    frame: dict[str, Any] = {
        "path_id": state.path_indices,
        "time_idx": time_idx,
        "time": state.time,
        "cash": accounting.cash,
        "hedge_mtm": (accounting.positions * hedge_values).sum(axis=1),
        "target_mtm": np.zeros(state.n_paths, dtype=np.float64) if target_values is None else target_values,
        "wealth_before_target_settlement": wealth_before,
        "target_settlement_value": target_settlement_value,
        "wealth_after_target_settlement": wealth_after,
        "transaction_costs_to_date": accounting.total_transaction_costs,
        "n_rebalances": accounting.n_rebalances,
    }
    if active_mask is not None:
        frame["active_mask"] = active_mask
    if exercise_mask is not None:
        frame["exercise_mask"] = exercise_mask
    if exercised is not None:
        frame["exercised"] = exercised
    for idx, instrument in enumerate(hedge_instruments):
        frame[f"position__{instrument.instrument_id}"] = accounting.positions[:, idx]
    return pd.DataFrame(frame)
