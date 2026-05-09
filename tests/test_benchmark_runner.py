from __future__ import annotations

from pathlib import Path

import pandas as pd

from rates_hedging.simulation.runner import (
    build_inner_model,
    build_instrument,
    build_strategy,
    run_hedging_experiment,
)
from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel


def test_paper_benchmark_runner_writes_parquet_outputs(tmp_path: Path) -> None:
    config = {
        "outer_model": {
            "name": "hull_white_1f",
            "scenario_id": "smoke",
            "n_paths": 64,
            "seed": 2,
            "times": {"start": 0.0, "end": 3.0, "dt": 0.25},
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
            "exercise_times": [1.0, 2.0, 3.0],
            "option_type": "payer",
            "underlying_swap": {
                "type": "vanilla_swap",
                "instrument_id": "underlying",
                "effective_time": 1.0,
                "maturity_time": 5.0,
                "fixed_rate": 0.03,
                "notional": 100.0,
                "payment_frequency": 1.0,
                "payer": True,
            },
        },
        "hedge_instruments": [],
        "strategy": {
            "name": "paper_semi_static_bond_option",
            "rebalance_frequency": "every_time",
            "retrain_times": [],
            "training": {
                "hidden_nodes": 16,
                "training_paths": 600,
                "seed": 5,
                "learning_rate": 2.0e-4,
                "batch_size": 32,
                "n_epochs": 40,
                "hedge_bond_maturities": [5.0],
            },
        },
        "accounting": {
            "target_position": "short",
            "transaction_cost": {"type": "proportional", "rate": 0.0},
            "logging_level": 1,
        },
        "outputs": {"directory": str(tmp_path / "run"), "save_plots": False},
    }

    outer_model = HullWhite1FOuterModel()
    artifacts = outer_model.generate_artifacts(config["outer_model"], tmp_path / "outer", mode="regenerate")
    result = run_hedging_experiment(
        target=build_instrument(config["target"]),
        hedge_instruments=[],
        strategy=build_strategy(config["strategy"]),
        inner_model=build_inner_model(config["inner_model"]),
        outer_artifacts=artifacts,
        config=config,
        output_dir=Path(config["outputs"]["directory"]),
    )

    output_dir = Path(config["outputs"]["directory"])
    assert (output_dir / "path_results.parquet").exists()
    assert (output_dir / "exercise_summary.parquet").exists()
    assert (output_dir / "training_diagnostics.parquet").exists()
    assert (output_dir / "portfolio_ladder.parquet").exists()
    assert (output_dir / "analysis" / "semistatic_training" / "boundary_weighting_summary.csv").exists()
    assert (output_dir / "analysis" / "semistatic_training" / "stage_0_boundary_weights.json").exists()

    path_results = pd.read_parquet(output_dir / "path_results.parquet")
    assert path_results.shape[0] == config["outer_model"]["n_paths"]
    for column in ["exercised", "exercise_time", "target_settlement_value", "hedging_error"]:
        assert column in path_results.columns
    assert result.exercise_summary is not None
