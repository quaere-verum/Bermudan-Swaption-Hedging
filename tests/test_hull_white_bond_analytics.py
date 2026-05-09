from __future__ import annotations

import numpy as np

from rates_hedging.models.inner.hull_white_1f import HullWhite1FInnerModel


def make_model() -> HullWhite1FInnerModel:
    return HullWhite1FInnerModel(
        mean_reversion=0.01,
        volatility=0.01,
        initial_curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        initial_zero_rates=np.array([0.03, 0.03, 0.03, 0.03, 0.03]),
    )


def make_state(time: float = 0.0, factor: float = 0.0):
    model = make_model()
    return model.state_from_factor_values(
        time=time,
        factor_values=np.full((4, 1), factor),
        curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        path_indices=np.arange(4),
        cash_numeraire=np.ones(4),
    )


def test_bond_prices_match_initial_curve_at_time_zero() -> None:
    model = make_model()
    state = make_state()
    maturities = np.array([0.25, 1.0, 5.0])
    price = model.bond_price_batch(0.0, state, maturities)
    expected = np.exp(-0.03 * maturities)
    np.testing.assert_allclose(price, np.broadcast_to(expected, price.shape), atol=1.0e-10)


def test_bond_prices_decrease_with_maturity() -> None:
    model = make_model()
    state = make_state()
    maturities = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    price = model.bond_price_batch(0.0, state, maturities)
    assert np.all(np.diff(price[0]) < 0.0)


def test_bond_option_put_call_parity() -> None:
    model = make_model()
    state = make_state(time=0.5, factor=0.01)
    expiry = 1.0
    maturity = 3.0
    strike = 0.9
    call = model.bond_option_price_batch(
        0.5,
        state,
        expiry_time=expiry,
        bond_maturity=maturity,
        strike=strike,
        option_type="call",
    )
    put = model.bond_option_price_batch(
        0.5,
        state,
        expiry_time=expiry,
        bond_maturity=maturity,
        strike=strike,
        option_type="put",
    )
    bond = model.bond_price_batch(0.5, state, np.array([maturity]))[:, 0]
    expiry_bond = model.bond_price_batch(0.5, state, np.array([expiry]))[:, 0]
    np.testing.assert_allclose(call - put, bond - strike * expiry_bond, atol=1.0e-8)


def test_bond_option_expiry_payoff_matches_intrinsic() -> None:
    model = make_model()
    state = make_state(time=1.0, factor=0.02)
    value = model.bond_option_price_batch(
        1.0,
        state,
        expiry_time=1.0,
        bond_maturity=3.0,
        strike=0.9,
        option_type="call",
    )
    underlying = model.bond_price_batch(1.0, state, np.array([3.0]))[:, 0]
    np.testing.assert_allclose(value, np.maximum(underlying - 0.9, 0.0))
