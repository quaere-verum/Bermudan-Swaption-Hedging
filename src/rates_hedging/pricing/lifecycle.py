"""Instrument lifecycle helpers used by pricing and simulation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rates_hedging.instruments.bond import ZeroCouponBondOption
from rates_hedging.instruments.swaption import EuropeanSwaption


def instrument_end_time(instrument) -> float | None:
    """Return the time after which an instrument should have zero MTM."""

    if isinstance(instrument, EuropeanSwaption):
        return float(instrument.expiry_time)
    if isinstance(instrument, ZeroCouponBondOption):
        return float(instrument.expiry_time)
    if hasattr(instrument, "maturity_time"):
        return float(instrument.maturity_time)
    return None


def expired_instrument_mask(hedge_instruments: Sequence, time: float) -> np.ndarray:
    """Return a boolean mask for instruments expired by `time`."""

    expiries = [instrument_end_time(instrument) for instrument in hedge_instruments]
    return np.asarray(
        [False if expiry is None else time >= expiry - 1.0e-12 for expiry in expiries],
        dtype=bool,
    )


def zero_expired_positions(positions: np.ndarray, hedge_instruments: Sequence, time: float) -> None:
    """Set expired instrument positions to zero in-place."""

    expired = expired_instrument_mask(hedge_instruments, time)
    if np.any(expired):
        positions[:, expired] = 0.0


__all__ = ["expired_instrument_mask", "instrument_end_time", "zero_expired_positions"]
