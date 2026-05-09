from __future__ import annotations

from pathlib import Path

import numpy as np

from rates_hedging.analytics.risk_explain import build_risk_explain
from rates_hedging.simulation.runner import build_inner_model, build_instrument, build_strategy, run_hedging_experiment
from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel


def test_front_office_risk_explain_builds_tables(tmp_path: Path) -> None:
    config = {
        "outer_model": {
            "name": "hull_white_1f",
            "scenario_id": "smoke",
            "n_paths": 48,
            "seed": 7,
            "times": {"start": 0.0, "end": 2.0, "dt": 0.25},
            "curve_node_times": [0.25, 0.5, 1.0, 2.0, 5.0],
            "initial_zero_rates": [0.03, 0.03, 0.03, 0.03, 0.03],
            "mean_reversion": 0.01,
            "volatility": 0.01,
        },
        "inner_model": {
            "name": "hull_white_1f",
            "pricing_priority": ["analytical", "tree", "monte_carlo"],
            "allow_monte_carlo_fallback": False,
            "mean_reversion": 0.01,
            "volatility": 0.01,
            "initial_curve_node_times": [0.25, 0.5, 1.0, 2.0, 5.0],
            "initial_zero_rates": [0.03, 0.03, 0.03, 0.03, 0.03],
        },
        "target": {
            "type": "bermudan_swaption",
            "instrument_id": "target",
            "exercise_times": [0.5, 1.0, 1.5],
            "option_type": "payer",
            "underlying_swap": {
                "type": "vanilla_swap",
                "instrument_id": "underlying",
                "effective_time": 0.5,
                "maturity_time": 2.0,
                "fixed_rate": 0.03,
                "notional": 100.0,
                "payment_frequency": 0.5,
                "payer": True,
            },
        },
        "hedge_instruments": [],
        "strategy": {
            "name": "paper_semi_static_bond_option",
            "rebalance_frequency": "every_time",
            "retrain_times": [],
            "training": {
                "hidden_nodes": 8,
                "training_paths": 200,
                "seed": 11,
                "learning_rate": 2.0e-4,
                "batch_size": 32,
                "n_epochs": 10,
                "hedge_bond_maturities": [2.0],
            },
        },
        "accounting": {
            "target_position": "short",
            "transaction_cost": {"type": "proportional", "rate": 0.0},
            "logging_level": 2,
        },
        "outputs": {"directory": str(tmp_path / "run"), "save_plots": False},
    }

    outer_model = HullWhite1FOuterModel()
    artifacts = outer_model.generate_artifacts(config["outer_model"], tmp_path / "outer", mode="regenerate")
    strategy = build_strategy(config["strategy"])
    result = run_hedging_experiment(
        target=build_instrument(config["target"]),
        hedge_instruments=[],
        strategy=strategy,
        inner_model=build_inner_model(config["inner_model"]),
        outer_artifacts=artifacts,
        config=config,
        output_dir=Path(config["outputs"]["directory"]),
    )

    full_hedge_universe = strategy.generated_hedge_instruments()
    explain = build_risk_explain(
        target=build_instrument(config["target"]),
        hedge_instruments=full_hedge_universe,
        strategy=strategy,
        inner_model=build_inner_model(config["inner_model"]),
        outer_artifacts=artifacts,
        sparse_trajectory=result.sparse_trajectory,
        position_trajectory=result.position_trajectory,
    )

    assert not explain.interval_table.empty
    assert not explain.bucket_table.empty
    assert np.all(np.isfinite(explain.interval_table["held_interval_pnl"].to_numpy()))
    assert np.all(np.isfinite(explain.interval_table["residual_pnl"].to_numpy()))
    assert explain.exercise_summary is not None
    assert np.all(np.isfinite(explain.exercise_summary["mean_exercise_gap"].to_numpy()))
