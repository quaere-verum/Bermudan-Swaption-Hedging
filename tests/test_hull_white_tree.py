from __future__ import annotations

import numpy as np

from rates_hedging.core.market_state import MarketScenarioBatch
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.instruments.swaption import EuropeanSwaption
from rates_hedging.models.inner.hull_white_1f import HullWhite1FInnerModel


def make_model(initial_rate: float = 0.03, substeps_between_events: int = 0) -> HullWhite1FInnerModel:
    curve_node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    return HullWhite1FInnerModel(
        mean_reversion=0.01,
        volatility=0.01,
        initial_curve_node_times=curve_node_times,
        initial_zero_rates=np.full(curve_node_times.shape[0], initial_rate),
        tree_config={
            "enabled": True,
            "substeps_between_events": substeps_between_events,
            "max_stddevs": 6.0,
            "max_nodes_per_time": 201,
            "cache_enabled": True,
        },
    )


def make_state(model: HullWhite1FInnerModel, factors: np.ndarray | list[float], time: float = 0.0):
    factor_array = np.asarray(factors, dtype=np.float64)[:, None]
    return model.state_from_factor_values(
        time=time,
        factor_values=factor_array,
        curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        path_indices=np.arange(factor_array.shape[0]),
        cash_numeraire=np.ones(factor_array.shape[0]),
    )


def make_european_swaption(strike: float = 0.03, option_type: str = "payer") -> EuropeanSwaption:
    swap = VanillaSwap(
        instrument_id="underlying_swap",
        effective_time=1.0,
        maturity_time=5.0,
        fixed_rate=strike,
        notional=100.0,
        payment_frequency=1.0,
        payer=option_type == "payer",
    )
    return EuropeanSwaption(
        instrument_id="european_swaption",
        expiry_time=1.0,
        underlying_swap=swap,
        option_type=option_type,
    )


def make_bermudan(exercise_times: list[float], strike: float = 0.03, option_type: str = "payer") -> BermudanSwaption:
    swap = VanillaSwap(
        instrument_id="underlying_swap",
        effective_time=exercise_times[0],
        maturity_time=5.0,
        fixed_rate=strike,
        notional=100.0,
        payment_frequency=1.0,
        payer=option_type == "payer",
    )
    return BermudanSwaption(
        instrument_id="bermudan_swaption",
        exercise_times=np.asarray(exercise_times, dtype=np.float64),
        underlying_swap=swap,
        option_type=option_type,
    )


def test_european_tree_converges_toward_analytic_price() -> None:
    factors = np.array([-0.01, 0.0, 0.01], dtype=np.float64)
    swaption = make_european_swaption()

    coarse_model = make_model(substeps_between_events=0)
    medium_model = make_model(substeps_between_events=2)
    fine_model = make_model(substeps_between_events=5)
    state = make_state(fine_model, factors)

    analytic = fine_model.value_analytic_batch(swaption, 0.0, state)
    coarse_tree = coarse_model.value_tree_batch(swaption, 0.0, make_state(coarse_model, factors))
    medium_tree = medium_model.value_tree_batch(swaption, 0.0, make_state(medium_model, factors))
    fine_tree = fine_model.value_tree_batch(swaption, 0.0, state)

    coarse_error = np.max(np.abs(coarse_tree - analytic))
    medium_error = np.max(np.abs(medium_tree - analytic))
    fine_error = np.max(np.abs(fine_tree - analytic))
    analytic_scale = np.max(np.abs(analytic))
    fine_relative_error = fine_error / analytic_scale

    assert medium_error < coarse_error
    assert fine_error < medium_error
    assert fine_relative_error < 0.01


def test_single_exercise_bermudan_matches_european_tree_and_analytic() -> None:
    model = make_model(substeps_between_events=4)
    state = make_state(model, np.array([-0.01, 0.0, 0.01], dtype=np.float64))
    european = make_european_swaption()
    bermudan = make_bermudan([1.0])

    european_tree = model.value_tree_batch(european, 0.0, state)
    european_analytic = model.value_analytic_batch(european, 0.0, state)
    bermudan_tree = model.bermudan_tree_price_batch(bermudan, 0.0, state)

    np.testing.assert_allclose(bermudan_tree, european_tree, atol=0.08)
    np.testing.assert_allclose(bermudan_tree, european_analytic, atol=0.12)


def test_payer_bermudan_tree_value_increases_with_initial_rates() -> None:
    low_model = make_model(initial_rate=0.02, substeps_between_events=4)
    high_model = make_model(initial_rate=0.04, substeps_between_events=4)
    target = make_bermudan([1.0, 2.0], strike=0.03, option_type="payer")

    low_price = low_model.bermudan_tree_price_batch(target, 0.0, make_state(low_model, [0.0]))[0]
    high_price = high_model.bermudan_tree_price_batch(target, 0.0, make_state(high_model, [0.0]))[0]

    assert high_price > low_price


def test_bermudan_tree_is_non_negative_and_above_intrinsic() -> None:
    model = make_model(substeps_between_events=4)
    state = make_state(model, np.array([-0.01, 0.0, 0.01], dtype=np.float64))
    target = make_bermudan([1.0, 2.0], strike=0.02, option_type="payer")

    tree_price = model.bermudan_tree_price_batch(target, 0.0, state)
    intrinsic = np.maximum(target.immediate_exercise_value_batch(0.0, state, model), 0.0)

    assert np.all(tree_price >= 0.0)
    assert np.all(tree_price >= intrinsic)


def test_tree_prices_batched_scenarios_consistently() -> None:
    model = make_model(substeps_between_events=3)
    target = make_bermudan([1.0, 2.0], strike=0.03, option_type="payer")
    scenario_factors = np.array(
        [
            [[-0.01], [0.0], [0.01]],
            [[-0.005], [0.005], [0.015]],
        ],
        dtype=np.float64,
    )
    scenario_states = [make_state(model, scenario_factors[scenario_idx, :, 0]) for scenario_idx in range(scenario_factors.shape[0])]
    n_scenarios, n_paths, _ = scenario_factors.shape
    scenario_state = MarketScenarioBatch(
        time=0.0,
        path_indices=np.arange(n_paths, dtype=np.int64),
        curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0], dtype=np.float64),
        zero_rates=np.stack([state.zero_rates for state in scenario_states], axis=0),
        cash_numeraire=np.ones((n_scenarios, n_paths), dtype=np.float64),
        calibration_curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0], dtype=np.float64),
        calibration_zero_rates=np.stack([state.resolved_calibration_zero_rates for state in scenario_states], axis=0),
        factor_values=scenario_factors,
        model_name=model.name,
        model_params=model.model_params,
    )

    batch_price = model.bermudan_tree_price_batch(target, 0.0, scenario_state)
    loop_price = np.vstack(
        [
            model.bermudan_tree_price_batch(target, 0.0, make_state(model, scenario_factors[scenario_idx, :, 0]))
            for scenario_idx in range(n_scenarios)
        ]
    )

    assert batch_price.shape == (n_scenarios, n_paths)
    np.testing.assert_allclose(batch_price, loop_price)


def test_tree_price_changes_with_calibration_curve() -> None:
    model = make_model(substeps_between_events=3)
    target = make_bermudan([1.0, 2.0], strike=0.03, option_type="payer")
    state = make_state(model, [0.0, 0.0, 0.0])
    bumped_state = state.with_calibration_curve(
        state.resolved_calibration_curve_node_times,
        state.resolved_calibration_zero_rates + 0.0025,
    )

    base_price = model.bermudan_tree_price_batch(target, 0.0, state)
    bumped_price = model.bermudan_tree_price_batch(target, 0.0, bumped_state)

    assert np.max(np.abs(bumped_price - base_price)) > 1.0e-6
    assert len(model._tree_cache) == 1


def test_tree_topology_is_reused_across_distinct_calibration_curves() -> None:
    model = make_model(substeps_between_events=3)
    target = make_bermudan([1.0, 2.0], strike=0.03, option_type="payer")
    state = make_state(model, [0.0, 0.0, 0.0, 0.0])
    shifts = np.array([0.0, 0.001, -0.0015, 0.002], dtype=np.float64)[:, None]
    scenario_state = state.with_calibration_curve(
        state.resolved_calibration_curve_node_times,
        state.resolved_calibration_zero_rates + shifts,
    )

    prices = model.bermudan_tree_price_batch(target, 0.0, scenario_state)

    assert prices.shape == (4,)
    assert np.unique(np.round(prices, 10)).shape[0] > 1
    assert len(model._tree_cache) == 1


def test_tree_accepts_time_dependent_sigma_topology() -> None:
    model = make_model(substeps_between_events=3)
    target = make_bermudan([1.0, 2.0], strike=0.03, option_type="payer")
    state = make_state(model, [0.0, 0.0])

    base_price = model.bermudan_tree_price_batch(target, 0.0, state)
    base_cache_size = len(model._tree_cache)

    original_sigma_by_step = model._tree_sigma_by_step

    def bumped_sigma_by_step(grid_times: np.ndarray) -> np.ndarray:
        sigma = original_sigma_by_step(grid_times)
        if sigma.size:
            sigma[sigma.shape[0] // 2 :] += 0.002
        return sigma

    model._tree_sigma_by_step = bumped_sigma_by_step  # type: ignore[method-assign]
    bumped_price = model.bermudan_tree_price_batch(target, 0.0, state)

    assert len(model._tree_cache) == base_cache_size + 1
    assert np.max(np.abs(bumped_price - base_price)) > 1.0e-6
