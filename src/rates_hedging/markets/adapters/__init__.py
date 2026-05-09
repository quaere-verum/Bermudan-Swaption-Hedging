"""Model-specific market adapter compatibility layer."""

from rates_hedging.markets.adapters.hw1f import HullWhiteStateView, require_hull_white_state
from rates_hedging.markets.adapters.smbm import (
    SwapMarketBergomiStateView,
    require_smbm_state,
    smbm_state_or_none,
)


def __getattr__(name: str):
    if name == "HullWhite1FOuterModel":
        from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel

        return HullWhite1FOuterModel
    if name == "SwapMarketBergomiOuterModel":
        from rates_hedging.models.outer.swap_market_bergomi import SwapMarketBergomiOuterModel

        return SwapMarketBergomiOuterModel
    raise AttributeError(name)


__all__ = [
    "HullWhite1FOuterModel",
    "HullWhiteStateView",
    "SwapMarketBergomiOuterModel",
    "SwapMarketBergomiStateView",
    "require_hull_white_state",
    "require_smbm_state",
    "smbm_state_or_none",
]
