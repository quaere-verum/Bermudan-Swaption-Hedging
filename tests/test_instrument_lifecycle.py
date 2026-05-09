from __future__ import annotations

import numpy as np

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.core.swaption_cube import ConstantNormalSwaptionCube
from rates_hedging.simulation.runner import hedge_values_matrix
from rates_hedging.instruments.bond import ZeroCouponBond, ZeroCouponBondOption
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.instruments.swaption import EuropeanSwaption
from rates_hedging.models.inner.bachelier import BachelierSwaptionCubePricingModel
from rates_hedging.models.inner.hull_white_1f import HullWhite1FInnerModel


def make_state(time: float = 1.0, rate: float = 0.05) -> MarketStateBatch:
    curve_node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    zero_rates = np.full((3, curve_node_times.shape[0]), rate)
    return MarketStateBatch(
        time=time,
        path_indices=np.arange(3),
        curve_node_times=curve_node_times,
        zero_rates=zero_rates,
        cash_numeraire=np.ones(3),
        swaption_cube=ConstantNormalSwaptionCube(normal_vol=0.01),
    )


def test_zero_coupon_bond_pays_once_and_has_zero_ex_cashflow_mtm() -> None:
    model = HullWhite1FInnerModel(
        mean_reversion=0.01,
        volatility=0.01,
        initial_curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        initial_zero_rates=np.full(5, 0.03),
    )
    state0 = make_state(time=0.5)
    state1 = make_state(time=1.0)
    bond = ZeroCouponBond("zcb", maturity_time=1.0, notional=10.0)

    np.testing.assert_allclose(bond.cashflow_batch(0.5, 1.0, state0, state1, model), 10.0)
    np.testing.assert_allclose(bond.value_batch(1.0, state1, model), 0.0)


def test_zero_coupon_bond_option_pays_intrinsic_once_and_has_zero_ex_cashflow_mtm() -> None:
    model = HullWhite1FInnerModel(
        mean_reversion=0.01,
        volatility=0.01,
        initial_curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        initial_zero_rates=np.full(5, 0.03),
    )
    state0 = make_state(time=0.5)
    state1 = make_state(time=1.0)
    option = ZeroCouponBondOption(
        "zcb_call",
        expiry_time=1.0,
        bond_maturity_time=3.0,
        strike=0.8,
        option_type="call",
        notional=2.0,
    )
    cashflow = option.cashflow_batch(0.5, 1.0, state0, state1, model)

    assert np.all(cashflow >= 0.0)
    np.testing.assert_allclose(option.value_batch(1.0, state1, model), 0.0)


def test_european_swaption_hedge_pays_intrinsic_and_runner_reports_zero_expired_mtm() -> None:
    model = BachelierSwaptionCubePricingModel()
    state0 = make_state(time=0.5)
    state1 = make_state(time=1.0, rate=0.05)
    swap = VanillaSwap(
        instrument_id="swap",
        effective_time=1.0,
        maturity_time=5.0,
        fixed_rate=0.02,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=True,
    )
    swaption = EuropeanSwaption("payer_swaption", expiry_time=1.0, underlying_swap=swap, option_type="payer")

    cashflow = swaption.cashflow_batch(0.5, 1.0, state0, state1, model)
    assert np.all(cashflow > 0.0)
    np.testing.assert_allclose(hedge_values_matrix([swaption], state1, model), 0.0)
