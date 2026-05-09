from __future__ import annotations

import numpy as np

from rates_hedging.core.market_state import MarketScenarioBatch, MarketStateBatch
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.markets.adapters.smbm import smbm_state_or_none
from rates_hedging.models.inner.base import InnerPricingModel


StateLike = MarketStateBatch | MarketScenarioBatch


class SmbmRealizedPricingModel:
    """
    Realized outer-market pricer for SMBM accounting.

    The SMBM primary tradable state is the raw coterminal swap-rate vector. For
    instruments matching that coterminal market, realized PVs preserve the raw
    swap rate and use the adapter curve only for annuity scaling. Unsupported
    instruments fall back to the supplied inner model on the adapter curve.
    """

    name = "swap_market_bergomi_realized"

    def __init__(self, fallback_model: InnerPricingModel) -> None:
        self.fallback_model = fallback_model

    def __getattr__(self, name: str):
        return getattr(self.fallback_model, name)

    def value_batch(self, instrument, valuation_time: float, state: StateLike) -> np.ndarray:
        if isinstance(instrument, VanillaSwap) and self._coterminal_swap_index(instrument, valuation_time, state) is not None:
            return self._coterminal_swap_value_batch(instrument, valuation_time, state)
        if isinstance(instrument, BermudanSwaption):
            return self.fallback_model.value_batch(instrument, valuation_time, state)
        return self.fallback_model.value_batch(instrument, valuation_time, state)

    def discount_factors_batch(self, valuation_time: float, state: StateLike, maturity_times: np.ndarray) -> np.ndarray:
        return self.fallback_model.discount_factors_batch(valuation_time, state, maturity_times)

    def forward_rate_batch(self, valuation_time: float, state: StateLike, start_time: float, end_time: float) -> np.ndarray:
        return self.fallback_model.forward_rate_batch(valuation_time, state, start_time, end_time)

    def annuity_batch(self, valuation_time: float, state: StateLike, swap: VanillaSwap) -> np.ndarray:
        return self.fallback_model.annuity_batch(valuation_time, state, swap)

    def swap_rate_batch(self, valuation_time: float, state: StateLike, swap: VanillaSwap) -> np.ndarray:
        swap_idx = self._coterminal_swap_index(swap, valuation_time, state)
        if swap_idx is None:
            return self.fallback_model.swap_rate_batch(valuation_time, state, swap)
        smbm_state = smbm_state_or_none(state)
        if smbm_state is None:
            return self.fallback_model.swap_rate_batch(valuation_time, state, swap)
        return smbm_state.coterminal_swap_rates[..., swap_idx]

    def swaption_intrinsic_value_batch(self, swaption, valuation_time: float, state: StateLike) -> np.ndarray:
        forward = self.swap_rate_batch(valuation_time, state, swaption.underlying_swap)
        annuity = self.annuity_batch(valuation_time, state, swaption.underlying_swap)
        delta = forward - swaption.strike
        signed = delta if swaption.option_type == "payer" else -delta
        return swaption.underlying_swap.notional * annuity * np.maximum(signed, 0.0)

    def _coterminal_swap_value_batch(
        self,
        swap: VanillaSwap,
        valuation_time: float,
        state: StateLike,
    ) -> np.ndarray:
        forward = self.swap_rate_batch(valuation_time, state, swap)
        annuity = self.annuity_batch(valuation_time, state, swap)
        spread = forward - swap.fixed_rate
        signed_spread = spread if swap.payer else -spread
        return swap.notional * annuity * signed_spread

    @staticmethod
    def _coterminal_swap_index(
        swap: VanillaSwap,
        valuation_time: float,
        state: StateLike,
    ) -> int | None:
        smbm_state = smbm_state_or_none(state)
        if smbm_state is None:
            return None
        return smbm_state.coterminal_swap_index(
            effective_time=swap.effective_time,
            maturity_time=swap.maturity_time,
            valuation_time=valuation_time,
        )
