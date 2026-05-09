from __future__ import annotations

import numpy as np

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.core.swaption_cube import ConstantNormalSwaptionCube
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.instruments.swaption import EuropeanSwaption
from rates_hedging.models.inner.bachelier import BachelierSwaptionCubePricingModel
from rates_hedging.models.inner.bumping import exposure_by_name, finite_difference_exposures
from rates_hedging.models.inner.hull_white_1f import HullWhite1FInnerModel


def make_state(rate: float = 0.03, vol: float = 0.01) -> MarketStateBatch:
    curve_node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    zero_rates = np.full((6, curve_node_times.shape[0]), rate)
    return MarketStateBatch(
        time=0.0,
        path_indices=np.arange(6),
        curve_node_times=curve_node_times,
        zero_rates=zero_rates,
        cash_numeraire=np.ones(6),
        swaption_cube=ConstantNormalSwaptionCube(normal_vol=vol),
    )


def make_instruments() -> tuple[EuropeanSwaption, VanillaSwap]:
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
    return target, hedge_swap


def test_scenario_bundle_is_deterministic() -> None:
    model = BachelierSwaptionCubePricingModel()
    state = make_state()

    first = model.calibrate_market(state).build_scenario_bundle(model.bumping_config)
    second = model.calibrate_market(state).build_scenario_bundle(model.bumping_config)

    np.testing.assert_allclose(first.rate_group.state.zero_rates, second.rate_group.state.zero_rates)
    assert first.rate_group.state.scenario_names == second.rate_group.state.scenario_names


def test_parallel_rate_exposure_matches_explicit_bump_and_revalue() -> None:
    model = BachelierSwaptionCubePricingModel()
    state = make_state()
    target, hedge_swap = make_instruments()
    bundle = model.calibrate_market(state).build_scenario_bundle(model.bumping_config)

    scenario_values = model.value_scenarios_batch(target, state.time, bundle.rate_group)
    scenario_delta = exposure_by_name(scenario_values, bundle.rate_group, "parallel_zero_rate")

    size = model.bumping_config["rate_shocks"]["parallel"]["size"]
    bumped_up = state.with_zero_rates(state.zero_rates + size)
    bumped_dn = state.with_zero_rates(state.zero_rates - size)
    explicit_delta = (model.value_batch(target, state.time, bumped_up) - model.value_batch(target, state.time, bumped_dn)) / (
        2.0 * size
    )

    np.testing.assert_allclose(scenario_delta, explicit_delta)

    hedge_values = model.value_scenarios_batch(hedge_swap, state.time, bundle.rate_group)
    hedge_delta = exposure_by_name(hedge_values, bundle.rate_group, "parallel_zero_rate")
    assert np.all(np.isfinite(hedge_delta))


def test_key_rate_and_vol_bucket_exposures_are_finite_and_applicable() -> None:
    model = BachelierSwaptionCubePricingModel(
        bumping_config={
            "vol_shocks": {
                "buckets": [
                    {"expiry": 1.0, "tenor": 4.0, "size": 1.0e-4},
                ]
            }
        }
    )
    state = make_state()
    target, hedge_swap = make_instruments()
    bundle = model.calibrate_market(state).build_scenario_bundle(model.bumping_config)

    rate_values = model.value_scenarios_batch(target, state.time, bundle.rate_group)
    rate_names, rate_exposures = finite_difference_exposures(rate_values, bundle.rate_group)
    assert any(name.startswith("key_rate_") for name in rate_names)
    assert np.all(np.isfinite(rate_exposures))

    assert bundle.vol_group is not None
    vol_values = model.value_scenarios_batch(target, state.time, bundle.vol_group)
    vol_names, vol_exposures = finite_difference_exposures(vol_values, bundle.vol_group)
    assert vol_names == ["vol_1x4"]
    assert np.all(np.isfinite(vol_exposures))

    swap_values = model.value_scenarios_batch(hedge_swap, state.time, bundle.vol_group)
    np.testing.assert_allclose(swap_values, np.broadcast_to(swap_values[0], swap_values.shape))


def make_hw_model() -> HullWhite1FInnerModel:
    curve_node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0], dtype=np.float64)
    return HullWhite1FInnerModel(
        mean_reversion=0.01,
        volatility=0.01,
        initial_curve_node_times=curve_node_times,
        initial_zero_rates=np.full(curve_node_times.shape[0], 0.03),
    )


def make_hw_state() -> MarketStateBatch:
    model = make_hw_model()
    factor_values = np.array([[-0.01], [0.0], [0.01], [0.015]], dtype=np.float64)
    return model.state_from_factor_values(
        time=0.0,
        factor_values=factor_values,
        curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0], dtype=np.float64),
        path_indices=np.arange(factor_values.shape[0]),
        cash_numeraire=np.ones(factor_values.shape[0]),
    )


def test_hw_explicit_curve_recalibration_bump_changes_prices() -> None:
    model = make_hw_model()
    state = make_hw_state()
    target, hedge_swap = make_instruments()
    size = 1.0e-4

    bumped_up = state.with_calibration_curve(
        state.resolved_calibration_curve_node_times,
        state.resolved_calibration_zero_rates + size,
    )
    bumped_dn = state.with_calibration_curve(
        state.resolved_calibration_curve_node_times,
        state.resolved_calibration_zero_rates - size,
    )

    target_change = model.value_batch(target, state.time, bumped_up) - model.value_batch(target, state.time, bumped_dn)
    hedge_change = model.value_batch(hedge_swap, state.time, bumped_up) - model.value_batch(hedge_swap, state.time, bumped_dn)

    assert np.max(np.abs(target_change)) > 1.0e-8
    assert np.max(np.abs(hedge_change)) > 1.0e-8


def test_hw_scenario_bundle_delta_matches_explicit_bump_and_revalue() -> None:
    model = make_hw_model()
    state = make_hw_state()
    target, hedge_swap = make_instruments()
    bundle = model.calibrate_market(state).build_scenario_bundle(model.bumping_config)

    scenario_values = model.value_scenarios_batch(target, state.time, bundle.rate_group)
    scenario_delta = exposure_by_name(scenario_values, bundle.rate_group, "parallel_zero_rate")

    size = model.bumping_config["rate_shocks"]["parallel"]["size"]
    bumped_up = state.with_calibration_curve(
        state.resolved_calibration_curve_node_times,
        state.resolved_calibration_zero_rates + size,
    )
    bumped_dn = state.with_calibration_curve(
        state.resolved_calibration_curve_node_times,
        state.resolved_calibration_zero_rates - size,
    )
    explicit_delta = (model.value_batch(target, state.time, bumped_up) - model.value_batch(target, state.time, bumped_dn)) / (
        2.0 * size
    )

    np.testing.assert_allclose(scenario_delta, explicit_delta, rtol=1.0e-5, atol=1.0e-5)

    hedge_values = model.value_scenarios_batch(hedge_swap, state.time, bundle.rate_group)
    hedge_delta = exposure_by_name(hedge_values, bundle.rate_group, "parallel_zero_rate")
    assert np.max(np.abs(hedge_delta)) > 1.0e-8


def test_hw_rate_bump_changes_calibration_curve_but_not_factors() -> None:
    model = make_hw_model()
    state = make_hw_state()
    bundle = model.calibrate_market(state).build_scenario_bundle(model.bumping_config)
    rate_state = bundle.rate_group.state

    np.testing.assert_allclose(rate_state.factor_values[0], rate_state.factor_values[1])
    np.testing.assert_allclose(rate_state.factor_values[0], rate_state.factor_values[2])
    np.testing.assert_allclose(rate_state.zero_rates[0], rate_state.zero_rates[1])
    np.testing.assert_allclose(rate_state.zero_rates[0], rate_state.zero_rates[2])
    assert np.max(np.abs(rate_state.calibration_zero_rates[1] - rate_state.calibration_zero_rates[0])) > 0.0
    assert np.max(np.abs(rate_state.calibration_zero_rates[2] - rate_state.calibration_zero_rates[0])) > 0.0
