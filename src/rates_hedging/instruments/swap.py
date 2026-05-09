from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rates_hedging.core.grids import regular_schedule
from rates_hedging.core.market_state import MarketStateBatch


@dataclass(frozen=True)
class VanillaSwap:
    """
    Single-curve fixed-for-floating vanilla swap specification.

    Parameters
    ----------
    payment_frequency:
        Year fraction between consecutive payment dates.

    Convention
    ----------
    `payer=True` means pay fixed and receive floating from the holder perspective.
    """

    instrument_id: str
    effective_time: float
    maturity_time: float
    fixed_rate: float
    notional: float
    payment_frequency: float
    payer: bool
    fixed_payment_times: np.ndarray = field(init=False)
    fixed_accruals: np.ndarray = field(init=False)
    float_reset_times: np.ndarray = field(init=False)
    float_payment_times: np.ndarray = field(init=False)
    float_accruals: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        schedule = regular_schedule(
            start=self.effective_time,
            end=self.maturity_time,
            frequency=self.payment_frequency,
        )
        payment_times = schedule[1:]
        reset_times = schedule[:-1]
        accruals = np.diff(schedule)
        object.__setattr__(self, "fixed_payment_times", payment_times)
        object.__setattr__(self, "fixed_accruals", accruals)
        object.__setattr__(self, "float_reset_times", reset_times)
        object.__setattr__(self, "float_payment_times", payment_times)
        object.__setattr__(self, "float_accruals", accruals)

    @property
    def tenor(self) -> float:
        return self.maturity_time - self.effective_time

    def value_batch(
        self,
        valuation_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        return model.value_batch(self, valuation_time, state)

    def cashflow_batch(
        self,
        start_time: float,
        end_time: float,
        state_start: MarketStateBatch,
        state_end: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        """
        Compute realized coupon cashflows in (start_time, end_time].

        Notes
        -----
        Floating coupons are fixed off the reset date. If the exact reset state is not one of the
        interval endpoints, the latest available state within the accounting loop is used as an
        approximation. This keeps Phase 1 fully array-based while remaining extensible to richer
        fixing caches later.
        """

        cashflow = np.zeros(state_end.batch_shape, dtype=np.float64)
        for reset_time, payment_time, accrual in zip(
            self.float_reset_times,
            self.float_payment_times,
            self.float_accruals,
            strict=True,
        ):
            if not (start_time < payment_time <= end_time + 1.0e-12):
                continue

            if np.isclose(reset_time, state_start.time):
                fixing_state = state_start
            elif np.isclose(reset_time, state_end.time):
                fixing_state = state_end
            elif reset_time <= state_start.time:
                fixing_state = state_start
            else:
                fixing_state = state_end

            forward = model.forward_rate_batch(
                valuation_time=fixing_state.time,
                state=fixing_state,
                start_time=max(reset_time, fixing_state.time),
                end_time=payment_time,
            )
            fixed_coupon = self.notional * self.fixed_rate * accrual
            float_coupon = self.notional * forward * accrual
            net_coupon = float_coupon - fixed_coupon if self.payer else fixed_coupon - float_coupon
            cashflow += net_coupon
        return cashflow

    def settlement_value_batch(
        self,
        settlement_time: float,
        state: MarketStateBatch,
        model: "InnerPricingModel",
    ) -> np.ndarray:
        return self.value_batch(settlement_time, state, model)


from rates_hedging.models.inner.base import InnerPricingModel
