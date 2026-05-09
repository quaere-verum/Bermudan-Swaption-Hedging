"""Batch valuation helpers used by simulation and accounting."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rates_hedging.pricing.lifecycle import expired_instrument_mask


def value_instrument_batch(instrument, state, pricing_model) -> np.ndarray:
    """Value one instrument on a market-state batch."""

    if hasattr(instrument, "value_batch"):
        return instrument.value_batch(state.time, state, pricing_model)
    return pricing_model.value_batch(instrument, state.time, state)


def hedge_values_matrix(hedge_instruments: Sequence, state, pricing_model) -> np.ndarray:
    """Value hedge instruments into an `(n_paths, n_instruments)` matrix."""

    if not hedge_instruments:
        return np.zeros((state.n_paths, 0), dtype=np.float64)
    values = np.column_stack(
        [value_instrument_batch(instrument, state, pricing_model) for instrument in hedge_instruments]
    )
    expired = expired_instrument_mask(hedge_instruments, state.time)
    if np.any(expired):
        values[:, expired] = 0.0
    return values


def coupon_matrix(hedge_instruments: Sequence, start_state, end_state, pricing_model) -> np.ndarray:
    """Compute interval coupon cashflows into an `(n_paths, n_instruments)` matrix."""

    if not hedge_instruments:
        return np.zeros((end_state.n_paths, 0), dtype=np.float64)
    return np.column_stack(
        [
            instrument.cashflow_batch(
                start_state.time,
                end_state.time,
                start_state,
                end_state,
                pricing_model,
            )
            for instrument in hedge_instruments
        ]
    )


__all__ = ["coupon_matrix", "hedge_values_matrix", "value_instrument_batch"]
