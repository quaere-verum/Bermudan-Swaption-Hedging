"""Swap market Bergomi market state adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rates_hedging.markets.state import StateLike


@dataclass(frozen=True)
class SwapMarketBergomiStateView:
    """SMBM-specific state extracted from a generic market batch."""

    coterminal_swap_rates: np.ndarray
    adapter_coterminal_swap_rates: np.ndarray | None
    bergomi_variances: np.ndarray | None
    funding_discount_to_terminal: np.ndarray | None
    model_params: dict[str, Any]

    @classmethod
    def from_state(cls, state: StateLike) -> "SwapMarketBergomiStateView":
        if state.coterminal_swap_rates is None:
            raise ValueError("SMBM state requires coterminal_swap_rates on the market state.")
        return cls(
            coterminal_swap_rates=np.asarray(state.coterminal_swap_rates, dtype=np.float64),
            adapter_coterminal_swap_rates=(
                None
                if state.adapter_coterminal_swap_rates is None
                else np.asarray(state.adapter_coterminal_swap_rates, dtype=np.float64)
            ),
            bergomi_variances=(
                None if state.bergomi_variances is None else np.asarray(state.bergomi_variances, dtype=np.float64)
            ),
            funding_discount_to_terminal=(
                None
                if state.funding_discount_to_terminal is None
                else np.asarray(state.funding_discount_to_terminal, dtype=np.float64)
            ),
            model_params={} if state.model_params is None else dict(state.model_params),
        )

    @property
    def terminal_maturity(self) -> float:
        return float(self.model_params.get("terminal_maturity", np.nan))

    @property
    def coterminal_expiries(self) -> np.ndarray:
        return np.asarray(self.model_params.get("coterminal_expiries", []), dtype=np.float64)

    def coterminal_swap_index(
        self,
        *,
        effective_time: float,
        maturity_time: float,
        valuation_time: float,
    ) -> int | None:
        if not np.isclose(float(maturity_time), self.terminal_maturity, atol=1.0e-10):
            return None
        if float(valuation_time) > float(effective_time) + 1.0e-10:
            return None
        matches = np.where(np.isclose(self.coterminal_expiries, float(effective_time), atol=1.0e-10))[0]
        if matches.size == 0:
            return None
        return int(matches[0])


def smbm_state_or_none(state: StateLike) -> SwapMarketBergomiStateView | None:
    """Return the SMBM view when the state carries SMBM fields."""

    if state.coterminal_swap_rates is None:
        return None
    return SwapMarketBergomiStateView.from_state(state)


def require_smbm_state(state: StateLike) -> SwapMarketBergomiStateView:
    """Return the SMBM-specific view or raise a clear error."""

    return SwapMarketBergomiStateView.from_state(state)


def __getattr__(name: str):
    if name == "SwapMarketBergomiOuterModel":
        from rates_hedging.models.outer.swap_market_bergomi import SwapMarketBergomiOuterModel

        return SwapMarketBergomiOuterModel
    raise AttributeError(name)


__all__ = [
    "SwapMarketBergomiOuterModel",
    "SwapMarketBergomiStateView",
    "require_smbm_state",
    "smbm_state_or_none",
]
