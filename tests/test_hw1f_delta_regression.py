from __future__ import annotations

from pathlib import Path

from rates_hedging.hedges.baselines.dynamic_delta import ParallelDeltaHedgeStrategy
from rates_hedging.hedges.baselines.no_hedge import NoHedgeStrategy
from rates_hedging.simulation.runner import build_inner_model, build_instrument, run_hedging_experiment
from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel


def make_experiment_config(*, dt: float) -> dict:
    return {
        "experiment_name": "hw1f_delta_regression",
        "outer_artifacts": {"mode": "regenerate"},
        "outer_model": {
            "name": "hull_white_1f",
            "scenario_id": f"regression_dt_{dt}",
            "n_paths": 256,
            "seed": 123,
            "times": {"start": 0.0, "end": 1.0, "dt": dt},
            "curve_node_times": [0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
            "initial_zero_rates": [0.03, 0.03, 0.03, 0.03, 0.03, 0.03],
            "mean_reversion": 0.01,
            "volatility": 0.01,
        },
        "inner_model": {
            "name": "hull_white_1f",
            "pricing_priority": ("analytical", "tree", "monte_carlo"),
            "allow_monte_carlo_fallback": False,
            "mean_reversion": 0.01,
            "volatility": 0.01,
            "initial_curve_node_times": [0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
            "initial_zero_rates": [0.03, 0.03, 0.03, 0.03, 0.03, 0.03],
            "bumping": {
                "reuse_random_streams": True,
                "simulation_paths_per_scenario": 0,
                "rate_shocks": {
                    "parallel": {"size": 1.0e-4},
                    "key_rate": {"nodes": None, "size": 1.0e-4},
                },
                "vol_shocks": {"buckets": []},
            },
            "tree": {
                "enabled": True,
                "substeps_between_events": 2,
                "max_stddevs": 6.0,
                "max_nodes_per_time": 201,
                "cache_enabled": True,
            },
        },
        "target": {
            "type": "european_swaption",
            "instrument_id": "target_swaption",
            "expiry_time": 1.0,
            "option_type": "payer",
            "settlement": "cash",
            "underlying_swap": {
                "type": "vanilla_swap",
                "instrument_id": "target_underlying_swap",
                "effective_time": 1.0,
                "maturity_time": 5.0,
                "fixed_rate": 0.03,
                "notional": 100_000_000.0,
                "payment_frequency": 1.0,
                "payer": True,
            },
        },
        "hedge_instruments": [
            {
                "type": "vanilla_swap",
                "instrument_id": "hedge_forward_start_swap",
                "effective_time": 1.0,
                "maturity_time": 5.0,
                "fixed_rate": 0.03,
                "notional": 100_000_000.0,
                "payment_frequency": 1.0,
                "payer": True,
            }
        ],
        "strategy": {
            "name": "parallel_delta_hedge",
            "rebalance_frequency": "monthly" if dt > 0.05 else "every_time",
            "bump": {"type": "parallel_zero_rate", "size": 1.0e-4},
            "retrain_times": [],
        },
        "accounting": {
            "target_position": "short",
            "transaction_cost": {"type": "proportional", "rate": 1.0e-4},
            "logging_level": 1,
        },
        "outputs": {"save_plots": False},
    }


def run_hw1f_delta_case(tmp_path: Path, *, dt: float, strategy) -> tuple[dict[str, float], object]:
    config = make_experiment_config(dt=dt)
    artifact_dir = tmp_path / f"artifacts_dt_{str(dt).replace('.', 'p')}"
    artifacts = HullWhite1FOuterModel().generate_artifacts(
        config["outer_model"],
        artifact_dir,
        mode="regenerate",
    )
    result = run_hedging_experiment(
        target=build_instrument(config["target"]),
        hedge_instruments=[build_instrument(item) for item in config["hedge_instruments"]],
        strategy=strategy,
        inner_model=build_inner_model(config["inner_model"]),
        outer_artifacts=artifacts,
        config=config,
        output_dir=None,
    )
    return result.metrics, result


def test_hw1f_delta_hedge_rebalances_and_differs_from_no_hedge(tmp_path: Path) -> None:
    delta_metrics, delta_result = run_hw1f_delta_case(tmp_path, dt=1.0 / 12.0, strategy=ParallelDeltaHedgeStrategy())
    no_hedge_metrics, no_hedge_result = run_hw1f_delta_case(tmp_path, dt=1.0 / 12.0, strategy=NoHedgeStrategy())

    assert delta_metrics["mean_n_rebalances"] > 0.0
    assert delta_metrics["mean_transaction_cost"] > 0.0
    assert delta_metrics["rmse_hedging_error"] < no_hedge_metrics["rmse_hedging_error"]
    assert not delta_result.path_results["hedging_error"].equals(no_hedge_result.path_results["hedging_error"])


def test_higher_frequency_hw1f_delta_hedge_improves_error_metrics(tmp_path: Path) -> None:
    monthly_metrics, _ = run_hw1f_delta_case(tmp_path, dt=1.0 / 12.0, strategy=ParallelDeltaHedgeStrategy())
    weekly_metrics, _ = run_hw1f_delta_case(tmp_path, dt=1.0 / 52.0, strategy=ParallelDeltaHedgeStrategy())

    assert weekly_metrics["mean_n_rebalances"] > monthly_metrics["mean_n_rebalances"]
    assert weekly_metrics["rmse_hedging_error"] < monthly_metrics["rmse_hedging_error"]
