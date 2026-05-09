from __future__ import annotations

from pathlib import Path

from rates_hedging.simulation.runner import (
    build_inner_model,
    build_instrument,
    build_strategy,
    run_hedging_experiment,
)
from rates_hedging.models.outer.deterministic_curve import DeterministicCurveOuterModel


def test_runner_smoke_with_no_hedge(tmp_path: Path) -> None:
    config = {
        "outer_model": {
            "name": "deterministic_curve",
            "scenario_id": "smoke",
            "n_paths": 32,
            "seed": 1,
            "times": {"start": 0.0, "end": 1.0, "dt": 0.25},
            "curve_node_times": [0.25, 0.5, 1.0, 2.0, 5.0],
            "initial_zero_rates": [0.03, 0.03, 0.03, 0.03, 0.03],
            "swaption_cube": {"type": "constant_normal", "normal_vol": 0.01},
        },
        "strategy": {"name": "no_hedge", "rebalance_frequency": "every_time", "retrain_times": []},
        "inner_model": {
            "name": "bachelier_swaption_cube",
            "pricing_priority": ["analytical", "tree", "monte_carlo"],
            "allow_monte_carlo_fallback": False,
        },
        "target": {
            "type": "european_swaption",
            "instrument_id": "target",
            "expiry_time": 1.0,
            "option_type": "payer",
            "settlement": "cash",
            "underlying_swap": {
                "type": "vanilla_swap",
                "instrument_id": "underlying",
                "effective_time": 1.0,
                "maturity_time": 2.0,
                "fixed_rate": 0.03,
                "notional": 1_000_000.0,
                "payment_frequency": 1.0,
                "payer": True,
            },
        },
        "hedge_instruments": [],
        "accounting": {
            "target_position": "short",
            "transaction_cost": {"type": "proportional", "rate": 0.0},
            "logging_level": 1,
        },
        "outputs": {"directory": str(tmp_path / "run"), "save_plots": False},
    }

    outer_model = DeterministicCurveOuterModel()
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

    assert result.path_results.shape[0] == config["outer_model"]["n_paths"]
    assert "mean_hedging_error" in result.metrics
