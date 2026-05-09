from __future__ import annotations

import numpy as np

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.core.swaption_cube import ConstantNormalSwaptionCube
from rates_hedging.hedges.baselines.dynamic_delta import ParallelDeltaHedgeStrategy
from rates_hedging.hedges.baselines.no_hedge import NoHedgeStrategy
from rates_hedging.hedges.baselines.static import StaticHedgeStrategy
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.instruments.swaption import EuropeanSwaption
from rates_hedging.models.inner.bachelier import BachelierSwaptionCubePricingModel


def make_state(rate: float = 0.03) -> MarketStateBatch:
    curve_node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    zero_rates = np.full((8, curve_node_times.shape[0]), rate)
    return MarketStateBatch(
        time=0.0,
        path_indices=np.arange(8),
        curve_node_times=curve_node_times,
        zero_rates=zero_rates,
        cash_numeraire=np.ones(8),
        swaption_cube=ConstantNormalSwaptionCube(normal_vol=0.01),
    )


def make_instruments():
    hedge_swap = VanillaSwap(
        instrument_id="hedge_swap",
        effective_time=0.0,
        maturity_time=5.0,
        fixed_rate=0.03,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=True,
    )
    target_swap = VanillaSwap(
        instrument_id="target_swap",
        effective_time=1.0,
        maturity_time=5.0,
        fixed_rate=0.03,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=True,
    )
    target = EuropeanSwaption(
        instrument_id="target_swaption",
        expiry_time=1.0,
        underlying_swap=target_swap,
        option_type="payer",
    )
    return target, [hedge_swap]


def test_no_hedge_returns_zero_positions() -> None:
    strategy = NoHedgeStrategy()
    state = make_state()
    target, hedges = make_instruments()
    positions = strategy.initialize_batch(target, hedges, state, BachelierSwaptionCubePricingModel())
    np.testing.assert_allclose(positions, 0.0)


def test_static_hedge_does_not_change_after_initialization() -> None:
    strategy = StaticHedgeStrategy(mode="delta")
    state = make_state()
    target, hedges = make_instruments()
    model = BachelierSwaptionCubePricingModel()
    initial = strategy.initialize_batch(target, hedges, state, model)
    rebalanced = strategy.rebalance_batch(1, target, hedges, state, model, initial.copy())
    np.testing.assert_allclose(initial, rebalanced)


def test_delta_hedge_returns_finite_positions() -> None:
    strategy = ParallelDeltaHedgeStrategy()
    state = make_state()
    target, hedges = make_instruments()
    positions = strategy.initialize_batch(target, hedges, state, BachelierSwaptionCubePricingModel())
    assert np.all(np.isfinite(positions))


def test_delta_hedge_sign_matches_target_exposure() -> None:
    strategy = ParallelDeltaHedgeStrategy()
    low_state = make_state(rate=0.02)
    high_state = make_state(rate=0.04)
    target, hedges = make_instruments()
    model = BachelierSwaptionCubePricingModel()
    low_positions = strategy.initialize_batch(target, hedges, low_state, model)
    high_positions = strategy.initialize_batch(target, hedges, high_state, model)
    assert np.all(high_positions >= 0.0)
    assert np.mean(high_positions) >= np.mean(low_positions)
