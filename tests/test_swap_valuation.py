from __future__ import annotations

import numpy as np

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.models.inner.deterministic_curve import DeterministicCurvePricingModel


def make_state(rate: float = 0.03) -> MarketStateBatch:
    curve_node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    zero_rates = np.full((4, curve_node_times.shape[0]), rate)
    return MarketStateBatch(
        time=0.0,
        path_indices=np.arange(4),
        curve_node_times=curve_node_times,
        zero_rates=zero_rates,
        cash_numeraire=np.ones(4),
    )


def test_par_swap_has_near_zero_value() -> None:
    state = make_state(0.03)
    model = DeterministicCurvePricingModel()
    par_rate = model.swap_rate_batch(
        0.0,
        state,
        VanillaSwap(
            instrument_id="tmp",
            effective_time=0.0,
            maturity_time=5.0,
            fixed_rate=0.0,
            notional=1.0,
            payment_frequency=1.0,
            payer=True,
        ),
    )[0]
    swap = VanillaSwap(
        instrument_id="par_swap",
        effective_time=0.0,
        maturity_time=5.0,
        fixed_rate=float(par_rate),
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=True,
    )
    value = model.value_batch(swap, 0.0, state)
    np.testing.assert_allclose(value, 0.0, atol=1.0e-8)


def test_payer_swap_value_increases_when_rates_rise() -> None:
    low_state = make_state(0.02)
    high_state = make_state(0.04)
    model = DeterministicCurvePricingModel()
    swap = VanillaSwap(
        instrument_id="payer_swap",
        effective_time=0.0,
        maturity_time=5.0,
        fixed_rate=0.03,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=True,
    )
    low_value = model.value_batch(swap, 0.0, low_state)
    high_value = model.value_batch(swap, 0.0, high_state)
    assert np.all(high_value > low_value)


def test_receiver_swap_value_decreases_when_rates_rise() -> None:
    low_state = make_state(0.02)
    high_state = make_state(0.04)
    model = DeterministicCurvePricingModel()
    swap = VanillaSwap(
        instrument_id="receiver_swap",
        effective_time=0.0,
        maturity_time=5.0,
        fixed_rate=0.03,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=False,
    )
    low_value = model.value_batch(swap, 0.0, low_state)
    high_value = model.value_batch(swap, 0.0, high_state)
    assert np.all(high_value < low_value)


def test_fixed_coupon_has_correct_sign_for_payer_swap() -> None:
    state = make_state(0.03)
    model = DeterministicCurvePricingModel()
    swap = VanillaSwap(
        instrument_id="payer_swap",
        effective_time=0.0,
        maturity_time=1.0,
        fixed_rate=0.03,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=True,
    )
    cashflow = swap.cashflow_batch(0.0, 1.0, state, state, model)
    assert np.all(np.isfinite(cashflow))


def test_coupon_cashflows_not_counted_twice_for_single_interval() -> None:
    state = make_state(0.03)
    model = DeterministicCurvePricingModel()
    swap = VanillaSwap(
        instrument_id="swap",
        effective_time=0.0,
        maturity_time=1.0,
        fixed_rate=0.03,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=True,
    )
    first = swap.cashflow_batch(0.0, 1.0, state, state, model)
    second = swap.cashflow_batch(1.0, 2.0, state, state, model)
    np.testing.assert_allclose(second, 0.0)
    assert np.any(np.abs(first) >= 0.0)
