from __future__ import annotations

from pathlib import Path

import numpy as np

from rates_hedging.hedges.semi_static.paper import PaperSemiStaticBondOptionStrategy
from rates_hedging.hedges.semi_static.paper import compute_boundary_weights
from rates_hedging.hedges.semi_static.paper import train_bermudan_swaption_semi_static
from rates_hedging.hedges.semi_static.universe import (
    LinearCombinationInstrument,
    build_stage_instrument_universe,
)
from rates_hedging.instruments.bond import ZeroCouponBondOption
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.instruments.swaption import EuropeanSwaption
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.models.inner.hull_white_1f import HullWhite1FInnerModel
from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel


def make_model(initial_rate: float = 0.03) -> HullWhite1FInnerModel:
    curve_node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    return HullWhite1FInnerModel(
        mean_reversion=0.01,
        volatility=0.01,
        initial_curve_node_times=curve_node_times,
        initial_zero_rates=np.full(curve_node_times.shape[0], initial_rate),
    )


def make_anchor_state(model: HullWhite1FInnerModel):
    return model.state_from_factor_values(
        time=0.0,
        factor_values=np.zeros((1, 1)),
        curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        path_indices=np.array([0]),
        cash_numeraire=np.array([1.0]),
    )


def make_target(exercise_times: list[float], fixed_rate: float = 0.03, option_type: str = "payer") -> BermudanSwaption:
    swap = VanillaSwap(
        instrument_id="underlying_swap",
        effective_time=exercise_times[0],
        maturity_time=5.0,
        fixed_rate=fixed_rate,
        notional=100.0,
        payment_frequency=1.0,
        payer=option_type == "payer",
    )
    return BermudanSwaption(
        instrument_id="target_bermudan",
        exercise_times=np.asarray(exercise_times, dtype=np.float64),
        underlying_swap=swap,
        option_type=option_type,
    )


def training_config() -> dict:
    return {
        "hidden_nodes": 24,
        "training_paths": 1500,
        "seed": 7,
        "learning_rate": 2.0e-4,
        "batch_size": 32,
        "n_epochs": 80,
        "hedge_bond_maturities": [5.0],
    }


def rich_training_config() -> dict:
    return {
        "hidden_nodes": 128,
        "training_paths": 10000,
        "seed": 7,
        "learning_rate": 2.0e-4,
        "batch_size": 32,
        "n_epochs": 400,
        "hedge_bond_maturities": [5.0],
    }


def test_single_exercise_bermudan_matches_mc_price(tmp_path: Path) -> None:
    model = make_model()
    target = make_target([1.0], fixed_rate=0.03, option_type="payer")
    result = train_bermudan_swaption_semi_static(
        target=target,
        state=make_anchor_state(model),
        inner_model=model,
        training_config=rich_training_config(),
    )

    outer_model = HullWhite1FOuterModel()
    artifacts = outer_model.generate_artifacts(
        {
            "name": "hull_white_1f",
            "scenario_id": "mc_check",
            "n_paths": 4000,
            "seed": 11,
            "times": {"start": 0.0, "end": 1.0, "dt": 1.0 / 52.0},
            "curve_node_times": [0.25, 0.5, 1.0, 2.0, 5.0],
            "initial_zero_rates": [0.03, 0.03, 0.03, 0.03, 0.03],
            "mean_reversion": 0.01,
            "volatility": 0.01,
        },
        tmp_path / "outer",
        mode="regenerate",
    )
    state = artifacts.state_batch(-1)
    payoff = np.maximum(target.immediate_exercise_value_batch(1.0, state, model), 0.0)
    discounted_mc = np.mean(payoff / artifacts.cash_numeraire[:, -1])
    assert abs(result.direct_price - discounted_mc) < 0.25


def test_training_loss_decreases_and_decomposition_matches_network() -> None:
    model = make_model()
    target = make_target([1.0, 2.0], fixed_rate=0.03, option_type="receiver")
    result = train_bermudan_swaption_semi_static(
        target=target,
        state=make_anchor_state(model),
        inner_model=model,
        training_config=training_config(),
    )

    first_diag = result.fit_diagnostics_by_date[0]
    assert first_diag.mse < first_diag.initial_mse

    step = result.portfolio_ladder[-1]
    sample_state = model.state_from_factor_values(
        time=step.exercise_time,
        factor_values=np.linspace(-0.02, 0.02, 25)[:, None],
        curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        path_indices=np.arange(25),
        cash_numeraire=np.ones(25),
    )
    features = step.feature_values_from_state(sample_state, model)
    network_payoff = step.network_payoff_from_features_batch(features)
    decomposed_payoff = step.payoff_batch(sample_state, model)
    np.testing.assert_allclose(network_payoff, decomposed_payoff, atol=1.0e-8)


def test_boundary_weights_peak_near_exercise_boundary() -> None:
    continuation = np.array([100.0, 100.0, 100.0])
    exercise = np.array([100.0, 150.0, 300.0])

    weights = compute_boundary_weights(
        continuation,
        exercise,
        lambda_boundary=4.0,
        eta_boundary=50.0,
        max_weight=4.0,
        normalize=False,
    )

    assert weights[0] > weights[1] > weights[2]
    assert weights.max() <= 4.0


def test_boundary_weighted_training_records_diagnostics() -> None:
    model = make_model()
    target = make_target([1.0, 2.0], fixed_rate=0.03, option_type="receiver")
    cfg = training_config()
    cfg["validation_fraction"] = 0.2
    cfg["boundary_weighting"] = {
        "enabled": True,
        "lambda_boundary": 3.0,
        "eta_boundary": 1.0,
        "max_weight": 5.0,
        "normalize": True,
    }

    result = train_bermudan_swaption_semi_static(
        target=target,
        state=make_anchor_state(model),
        inner_model=model,
        training_config=cfg,
    )

    frame = result.boundary_weighting_frame()
    assert frame["boundary_weighting_used"].all()
    assert np.all(frame["effective_sample_size"].to_numpy() > 0.0)
    assert np.all(np.isfinite(frame["weighted_train_mse"].to_numpy()))
    assert np.all(np.isfinite(frame["unweighted_validation_mse"].to_numpy()))


def test_rich_swaption_universe_training_produces_explicit_instrument_positions() -> None:
    model = make_model()
    target = make_target([1.0, 2.0], fixed_rate=0.03, option_type="receiver")
    cfg = training_config()
    cfg["validation_fraction"] = 0.2
    cfg["instrument_universe"] = {
        "name": "rich_swaption_grid",
        "include_cash": True,
        "include_coterminal_swaptions": True,
        "include_adjacent_expiries": False,
        "include_adjacent_tenors": False,
        "include_payer_receiver": True,
        "expiry_offsets_years": [0.0],
        "tenor_offsets_years": [0.0],
        "strike_offsets_bps": [-25.0, 0.0, 25.0],
        "min_price": 1.0e-12,
        "variance_floor": 1.0e-14,
        "regularization": {"enabled": True, "l2": 1.0e-8, "l1": 0.0},
        "constraints": {"allow_short_positions": True, "max_abs_weight": None},
    }

    result = train_bermudan_swaption_semi_static(
        target=target,
        state=make_anchor_state(model),
        inner_model=model,
        training_config=cfg,
    )

    summary = result.semistatic_instrument_universe_summary_frame()
    assert not summary.empty
    assert int(summary["n_used_instruments"].min()) > 0
    assert any(step.explicit_quantities.size > 0 for step in result.portfolio_ladder)
    stage_tables = result.semistatic_instrument_stage_tables()
    assert "stage_0_instrument_summary" in stage_tables
    assert "fitted_weight" in stage_tables["stage_0_instrument_summary"].columns


def test_named_rich_universes_build_expected_instrument_families() -> None:
    model = make_model()
    target = make_target([1.0, 2.0, 3.0, 4.0], fixed_rate=0.03, option_type="receiver")
    anchor = make_anchor_state(model)

    universe_a = build_stage_instrument_universe(
        config={"name": "universe_a_coterminal_swaptions", "include_cash": False},
        step_index=0,
        start_time=0.0,
        exercise_time=1.0,
        target=target,
        anchor_state=anchor,
        inner_model=model,
    )
    assert any(isinstance(instrument, EuropeanSwaption) for instrument in universe_a.instruments)
    assert set(universe_a.metadata["component"]) == {"coterminal_swaption"}
    assert {"payer", "receiver"}.issubset(set(universe_a.metadata["option_type"]))

    universe_c = build_stage_instrument_universe(
        config={"name": "universe_c_bond_options", "include_cash": False},
        step_index=0,
        start_time=0.0,
        exercise_time=1.0,
        target=target,
        anchor_state=anchor,
        inner_model=model,
    )
    assert any(isinstance(instrument, ZeroCouponBondOption) for instrument in universe_c.instruments)
    assert set(universe_c.metadata["instrument_class"]) == {"zero_coupon_bond_option"}

    universe_e = build_stage_instrument_universe(
        config={"name": "universe_e_straddle_strangle_diagnostics", "include_cash": False},
        step_index=0,
        start_time=0.0,
        exercise_time=1.0,
        target=target,
        anchor_state=anchor,
        inner_model=model,
    )
    assert all(isinstance(instrument, LinearCombinationInstrument) for instrument in universe_e.instruments)
    assert {"atm_straddle", "strangle_25bp", "payer_butterfly_50bp"}.issubset(
        set(universe_e.metadata["component"])
    )


def test_exercise_policy_uses_h_greater_equal_c() -> None:
    model = make_model()
    target = make_target([1.0, 2.0], fixed_rate=0.03, option_type="payer")
    result = train_bermudan_swaption_semi_static(
        target=target,
        state=make_anchor_state(model),
        inner_model=model,
        training_config=training_config(),
    )
    state = model.state_from_factor_values(
        time=1.0,
        factor_values=np.array([[-0.03], [0.0], [0.03]]),
        curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        path_indices=np.arange(3),
        cash_numeraire=np.ones(3),
    )
    continuation = result.portfolio_ladder[1].price_batch(state, model)
    exercise = target.immediate_exercise_value_batch(1.0, state, model)
    strategy = PaperSemiStaticBondOptionStrategy(training_config=training_config())
    strategy.training_result = result
    event = strategy.monitor_event_batch(
        time_idx=1,
        target=target,
        state=state,
        inner_model=model,
        active_mask=np.array([True, True, True]),
    )
    np.testing.assert_array_equal(event.exercise_mask, exercise >= continuation)


def test_payer_bermudan_value_increases_with_rates() -> None:
    low_model = make_model(initial_rate=0.02)
    high_model = make_model(initial_rate=0.04)
    target = make_target([1.0, 2.0], fixed_rate=0.03, option_type="payer")
    low = train_bermudan_swaption_semi_static(
        target=target,
        state=make_anchor_state(low_model),
        inner_model=low_model,
        training_config=training_config(),
    ).direct_price
    high = train_bermudan_swaption_semi_static(
        target=target,
        state=make_anchor_state(high_model),
        inner_model=high_model,
        training_config=training_config(),
    ).direct_price
    assert high > low
