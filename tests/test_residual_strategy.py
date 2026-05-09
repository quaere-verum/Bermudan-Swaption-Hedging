from __future__ import annotations

import numpy as np

from rates_hedging.hedges.semi_static.paper import PaperSemiStaticBondOptionStrategy
from rates_hedging.hedges.overlays.residual import PaperSemiStaticResidualDeltaStrategy
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.models.inner.hull_white_1f import HullWhite1FInnerModel


def make_model() -> HullWhite1FInnerModel:
    curve_node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
    return HullWhite1FInnerModel(
        mean_reversion=0.01,
        volatility=0.01,
        initial_curve_node_times=curve_node_times,
        initial_zero_rates=np.full(curve_node_times.shape[0], 0.03),
        bumping_config={"rate_shocks": {"key_rate": {"nodes": []}}},
    )


def make_state(model: HullWhite1FInnerModel):
    return model.state_from_factor_values(
        time=0.0,
        factor_values=np.zeros((4, 1)),
        curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        path_indices=np.arange(4),
        cash_numeraire=np.ones(4),
    )


def make_target() -> BermudanSwaption:
    swap = VanillaSwap(
        instrument_id="underlying",
        effective_time=1.0,
        maturity_time=5.0,
        fixed_rate=0.03,
        notional=100.0,
        payment_frequency=1.0,
        payer=True,
    )
    return BermudanSwaption(
        instrument_id="target",
        exercise_times=np.array([1.0, 2.0, 3.0, 4.0]),
        underlying_swap=swap,
        option_type="payer",
    )


def training_config() -> dict:
    return {
        "hidden_nodes": 8,
        "training_paths": 400,
        "seed": 3,
        "learning_rate": 2.0e-4,
        "batch_size": 32,
        "n_epochs": 20,
        "hedge_bond_maturities": [5.0],
    }


def train_strategy(strategy, target, model, state) -> None:
    strategy.on_train_time(
        time_idx=0,
        target=target,
        hedge_instruments=[],
        state=state,
        inner_model=model,
        outer_artifacts=None,
    )


def test_residual_strategy_without_overlay_matches_paper_positions() -> None:
    model = make_model()
    state = make_state(model)
    target = make_target()
    paper = PaperSemiStaticBondOptionStrategy(training_config=training_config())
    residual = PaperSemiStaticResidualDeltaStrategy(training_config=training_config())
    train_strategy(paper, target, model, state)
    train_strategy(residual, target, model, state)

    paper_hedges = paper.generated_hedge_instruments()
    residual_hedges = residual.generated_hedge_instruments()
    paper_positions = paper.initialize_batch(target, paper_hedges, state, model)
    residual_positions = residual.initialize_batch(target, residual_hedges, state, model)

    assert len(paper_hedges) == len(residual_hedges)
    np.testing.assert_allclose(residual_positions, paper_positions)


def test_residual_strategy_adds_finite_overlay_positions() -> None:
    model = make_model()
    state = make_state(model)
    target = make_target()
    residual = PaperSemiStaticResidualDeltaStrategy(training_config=training_config(), ridge=1.0e-8)
    train_strategy(residual, target, model, state)
    overlay_swap = VanillaSwap(
        instrument_id="overlay_swap",
        effective_time=1.0,
        maturity_time=5.0,
        fixed_rate=0.03,
        notional=100.0,
        payment_frequency=1.0,
        payer=True,
    )
    hedge_universe = residual.generated_hedge_instruments() + [overlay_swap]
    positions = residual.initialize_batch(target, hedge_universe, state, model)

    assert positions.shape == (state.n_paths, len(hedge_universe))
    assert np.all(np.isfinite(positions))
    assert np.max(np.abs(positions[:, -1])) > 0.0


def test_residual_strategy_defaults_to_parallel_exposure_only() -> None:
    model = HullWhite1FInnerModel(
        mean_reversion=0.01,
        volatility=0.01,
        initial_curve_node_times=np.array([0.25, 0.5, 1.0, 2.0, 5.0]),
        initial_zero_rates=np.full(5, 0.03),
        bumping_config={"rate_shocks": {"key_rate": {"nodes": [1.0, 2.0]}}},
    )
    state = make_state(model)
    target = make_target()
    residual = PaperSemiStaticResidualDeltaStrategy(training_config=training_config(), ridge=1.0e-8)
    train_strategy(residual, target, model, state)
    overlay_swap = VanillaSwap(
        instrument_id="overlay_swap",
        effective_time=1.0,
        maturity_time=5.0,
        fixed_rate=0.03,
        notional=100.0,
        payment_frequency=1.0,
        payer=True,
    )
    residual.initialize_batch(target, residual.generated_hedge_instruments() + [overlay_swap], state, model)
    metadata = residual.export_training_tables()["scenario_bundle_metadata"]

    assert set(metadata["pair_name"]) == {"parallel_zero_rate", "key_rate_1p0", "key_rate_2p0"}
    used = metadata.loc[metadata["used_for_overlay_solve"], "pair_name"].unique().tolist()
    assert used == ["parallel_zero_rate"]
