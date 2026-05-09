"""Product specifications exposed through the practitioner-facing package."""

from rates_hedging.products.base import Instrument
from rates_hedging.products.bermudan_swaptions import BermudanSwaption
from rates_hedging.products.bonds import ZeroCouponBond, ZeroCouponBondOption
from rates_hedging.products.european_swaptions import EuropeanSwaption
from rates_hedging.products.swaps import VanillaSwap

__all__ = [
    "BermudanSwaption",
    "EuropeanSwaption",
    "Instrument",
    "VanillaSwap",
    "ZeroCouponBond",
    "ZeroCouponBondOption",
]
