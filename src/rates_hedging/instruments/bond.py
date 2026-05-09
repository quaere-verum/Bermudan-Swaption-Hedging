from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from rates_hedging.core.market_state import MarketStateBatch


@dataclass(frozen=True)
class ZeroCouponBond:
    """Zero-coupon bond with analytical mark-to-market and deterministic payoff."""

    instrument_id: str
    maturity_time: float
    notional: float = 1.0

    def value_batch(
        self,
        valuation_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        if valuation_time >= self.maturity_time - 1.0e-12:
            return np.zeros(state.batch_shape, dtype=np.float64)
        return self.notional * model.bond_price_batch(
            valuation_time,
            state,
            np.asarray([self.maturity_time], dtype=np.float64),
        )[..., 0]

    def cashflow_batch(
        self,
        start_time: float,
        end_time: float,
        state_start: MarketStateBatch,
        state_end: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        del state_start, model
        if start_time < self.maturity_time <= end_time + 1.0e-12:
            return np.full(state_end.batch_shape, self.notional, dtype=np.float64)
        return np.zeros(state_end.batch_shape, dtype=np.float64)

    def settlement_value_batch(
        self,
        settlement_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        if settlement_time >= self.maturity_time - 1.0e-12:
            return np.full(state.batch_shape, self.notional, dtype=np.float64)
        return self.value_batch(settlement_time, state, model)


@dataclass(frozen=True)
class ZeroCouponBondOption:
    """European call/put on a zero-coupon bond."""

    instrument_id: str
    expiry_time: float
    bond_maturity_time: float
    strike: float
    option_type: Literal["call", "put"]
    notional: float = 1.0

    @property
    def maturity_time(self) -> float:
        return self.expiry_time

    def value_batch(
        self,
        valuation_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        if valuation_time >= self.expiry_time - 1.0e-12:
            return np.zeros(state.batch_shape, dtype=np.float64)
        return self.notional * model.bond_option_price_batch(
            valuation_time,
            state,
            expiry_time=self.expiry_time,
            bond_maturity=self.bond_maturity_time,
            strike=self.strike,
            option_type=self.option_type,
        )

    def cashflow_batch(
        self,
        start_time: float,
        end_time: float,
        state_start: MarketStateBatch,
        state_end: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        del state_start
        if start_time < self.expiry_time <= end_time + 1.0e-12:
            return self.settlement_value_batch(self.expiry_time, state_end, model)
        return np.zeros(state_end.batch_shape, dtype=np.float64)

    def settlement_value_batch(
        self,
        settlement_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        if settlement_time < self.expiry_time - 1.0e-12:
            return self.value_batch(settlement_time, state, model)
        underlying = model.bond_price_batch(
            settlement_time,
            state,
            np.asarray([self.bond_maturity_time], dtype=np.float64),
        )[..., 0]
        if self.option_type == "call":
            return self.notional * np.maximum(underlying - self.strike, 0.0)
        return self.notional * np.maximum(self.strike - underlying, 0.0)


from rates_hedging.models.inner.base import InnerPricingModel
