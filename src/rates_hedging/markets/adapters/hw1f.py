"""Hull-White 1-factor market state adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rates_hedging.markets.state import StateLike


@dataclass(frozen=True)
class HullWhiteStateView:
    """HW1F-specific state extracted from a generic market batch."""

    factor_values: np.ndarray
    model_params: dict[str, Any]

    @classmethod
    def from_state(cls, state: StateLike) -> "HullWhiteStateView":
        if state.factor_values is None:
            raise ValueError("Hull-White state requires factor_values on the market state.")
        factors = np.asarray(state.factor_values, dtype=np.float64)
        if factors.ndim == 1:
            factors = factors[..., None]
        return cls(
            factor_values=factors,
            model_params={} if state.model_params is None else dict(state.model_params),
        )


def require_hull_white_state(state: StateLike) -> HullWhiteStateView:
    """Return the HW1F-specific view or raise a clear error."""

    return HullWhiteStateView.from_state(state)


def __getattr__(name: str):
    if name == "HullWhite1FOuterModel":
        from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel

        return HullWhite1FOuterModel
    raise AttributeError(name)


__all__ = ["HullWhite1FOuterModel", "HullWhiteStateView", "require_hull_white_state"]
