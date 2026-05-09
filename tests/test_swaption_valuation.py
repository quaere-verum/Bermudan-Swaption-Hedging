from __future__ import annotations

import numpy as np

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.core.swaption_cube import ConstantNormalSwaptionCube
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.instruments.swaption import EuropeanSwaption
from rates_hedging.models.inner.bachelier import BachelierSwaptionCubePricingModel


def make_state(rate: float = 0.03, vol: float = 0.01, time: float = 0.0) -> MarketStateBatch:
    curve_node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    zero_rates = np.full((3, curve_node_times.shape[0]), rate)
    return MarketStateBatch(
        time=time,
        path_indices=np.arange(3),
        curve_node_times=curve_node_times,
        zero_rates=zero_rates,
        cash_numeraire=np.ones(3),
        swaption_cube=ConstantNormalSwaptionCube(normal_vol=vol),
    )


def make_swaption(strike: float = 0.03, option_type: str = "payer") -> EuropeanSwaption:
    swap = VanillaSwap(
        instrument_id="underlying",
        effective_time=1.0,
        maturity_time=5.0,
        fixed_rate=strike,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=option_type == "payer",
    )
    return EuropeanSwaption(
        instrument_id="swaption",
        expiry_time=1.0,
        underlying_swap=swap,
        option_type=option_type,
    )


def test_swaption_value_is_non_negative() -> None:
    model = BachelierSwaptionCubePricingModel()
    value = model.value_batch(make_swaption(), 0.0, make_state())
    assert np.all(value >= 0.0)


def test_swaption_value_increases_with_volatility() -> None:
    model = BachelierSwaptionCubePricingModel()
    low = model.value_batch(make_swaption(), 0.0, make_state(vol=0.005))
    high = model.value_batch(make_swaption(), 0.0, make_state(vol=0.02))
    assert np.all(high > low)


def test_payer_swaption_value_increases_with_forward_rate() -> None:
    model = BachelierSwaptionCubePricingModel()
    low = model.value_batch(make_swaption(), 0.0, make_state(rate=0.02))
    high = model.value_batch(make_swaption(), 0.0, make_state(rate=0.04))
    assert np.all(high > low)


def test_expired_otm_swaption_settles_to_zero() -> None:
    model = BachelierSwaptionCubePricingModel()
    state = make_state(rate=0.01, time=1.0)
    value = make_swaption(strike=0.05).settlement_value_batch(1.0, state, model)
    np.testing.assert_allclose(value, 0.0)


def test_expired_itm_swaption_settles_to_intrinsic_value() -> None:
    model = BachelierSwaptionCubePricingModel()
    state = make_state(rate=0.05, time=1.0)
    swaption = make_swaption(strike=0.02)
    intrinsic = model.swaption_intrinsic_value_batch(swaption, 1.0, state)
    settled = swaption.settlement_value_batch(1.0, state, model)
    np.testing.assert_allclose(settled, intrinsic)


def test_zero_volatility_price_equals_intrinsic_when_tau_positive() -> None:
    model = BachelierSwaptionCubePricingModel()
    state = make_state(rate=0.05, vol=0.0)
    swaption = make_swaption(strike=0.02)
    value = model.value_batch(swaption, 0.0, state)
    intrinsic = model.swaption_intrinsic_value_batch(swaption, 0.0, state)
    np.testing.assert_allclose(value, intrinsic)
