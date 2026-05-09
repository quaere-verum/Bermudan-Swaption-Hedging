from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rates_hedging.core.artifacts import make_config_hash
from rates_hedging.simulation.runner import build_inner_model, build_instrument, build_strategy, run_hedging_experiment
from rates_hedging.simulation.shared_artifacts import (
    build_hw_tree_exercise_policy_artifact,
    build_target_premium_artifact,
    load_exercise_policy_artifact,
    load_target_premium_artifact,
)
from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel


def _shared_artifact_config(tmp_path: Path) -> dict:
    return {
        "outer_model": {
            "name": "hull_white_1f",
            "scenario_id": "shared_policy_smoke",
            "n_paths": 24,
            "seed": 17,
            "times": {"start": 0.0, "end": 3.0, "dt": 1.0},
            "curve_node_times": [0.25, 0.5, 1.0, 2.0, 3.0, 5.0],
            "initial_zero_rates": [0.03] * 6,
            "mean_reversion": 0.01,
            "volatility": 0.01,
        },
        "inner_model": {
            "name": "hull_white_1f",
            "mean_reversion": 0.01,
            "volatility": 0.01,
            "initial_curve_node_times": [0.25, 0.5, 1.0, 2.0, 3.0, 5.0],
            "initial_zero_rates": [0.03] * 6,
            "tree": {"enabled": True, "substeps_between_events": 1, "cache_enabled": True},
        },
        "target": {
            "type": "bermudan_swaption",
            "instrument_id": "target",
            "exercise_times": [1.0, 2.0, 3.0],
            "option_type": "receiver",
            "underlying_swap": {
                "type": "vanilla_swap",
                "instrument_id": "underlying",
                "effective_time": 1.0,
                "maturity_time": 5.0,
                "fixed_rate": 0.03045453395351685,
                "notional": 1000.0,
                "payment_frequency": 1.0,
                "payer": False,
            },
        },
        "hedge_instruments": [],
        "strategy": {"name": "no_hedge", "rebalance_frequency": "every_time", "retrain_times": []},
        "accounting": {"target_position": "short", "transaction_cost": {"type": "proportional", "rate": 0.0}, "logging_level": 1},
        "outputs": {"directory": str(tmp_path / "run"), "save_plots": False},
    }


def _artifact_metadata(config: dict, artifacts) -> dict:
    return {
        "policy_name": "hw_tree",
        "target_hash": make_config_hash(config["target"]),
        "inner_model_hash": make_config_hash(config["inner_model"]),
        "outer_artifact_hash": artifacts.metadata["config_hash"],
        "premium_method": "hw_tree_t0",
    }


def test_target_premium_artifact_roundtrip_and_hash_validation(tmp_path: Path) -> None:
    config = _shared_artifact_config(tmp_path)
    artifacts = HullWhite1FOuterModel().generate_artifacts(config["outer_model"], tmp_path / "outer", mode="regenerate")
    target = build_instrument(config["target"])
    inner_model = build_inner_model(config["inner_model"])
    premium = build_target_premium_artifact(
        target=target,
        state=artifacts.state_batch(0),
        inner_model=inner_model,
        metadata=_artifact_metadata(config, artifacts),
    )
    premium.save(tmp_path / "premium")
    loaded = load_target_premium_artifact(tmp_path / "premium")

    np.testing.assert_allclose(loaded.values, premium.values)
    loaded.validate(
        n_paths=config["outer_model"]["n_paths"],
        target_hash=make_config_hash(config["target"]),
        inner_model_hash=make_config_hash(config["inner_model"]),
        outer_artifact_hash=artifacts.metadata["config_hash"],
    )
    with pytest.raises(ValueError):
        loaded.validate(n_paths=config["outer_model"]["n_paths"], target_hash="wrong")


def test_shared_exercise_policy_forces_identical_exercise_across_strategies(tmp_path: Path) -> None:
    config = _shared_artifact_config(tmp_path)
    artifacts = HullWhite1FOuterModel().generate_artifacts(config["outer_model"], tmp_path / "outer", mode="regenerate")
    target = build_instrument(config["target"])
    inner_model_config = config["inner_model"]
    inner_model = build_inner_model(inner_model_config)
    metadata = _artifact_metadata(config, artifacts)
    premium = build_target_premium_artifact(
        target=target,
        state=artifacts.state_batch(0),
        inner_model=inner_model,
        metadata=metadata,
    )
    exercise_policy = build_hw_tree_exercise_policy_artifact(
        target=target,
        outer_artifacts=artifacts,
        inner_model=inner_model,
        metadata=metadata,
    )
    premium.save(tmp_path / "premium")
    exercise_policy.save(tmp_path / "exercise")
    exercise_policy.validate(
        n_paths=config["outer_model"]["n_paths"],
        times=artifacts.times,
        target_hash=metadata["target_hash"],
        inner_model_hash=metadata["inner_model_hash"],
        outer_artifact_hash=metadata["outer_artifact_hash"],
    )

    no_hedge_cfg = deepcopy(config)
    no_hedge_cfg["strategy"] = {"name": "no_hedge", "rebalance_frequency": "every_time", "retrain_times": []}
    no_hedge = run_hedging_experiment(
        target=target,
        hedge_instruments=[],
        strategy=build_strategy(no_hedge_cfg["strategy"]),
        inner_model=build_inner_model(inner_model_config),
        outer_artifacts=artifacts,
        config=no_hedge_cfg,
        output_dir=tmp_path / "no_hedge",
        target_premium_override=premium,
        exercise_policy=exercise_policy,
    )

    paper_cfg = deepcopy(config)
    paper_cfg["strategy"] = {
        "name": "paper_semi_static_bond_option",
        "rebalance_frequency": "every_time",
        "retrain_times": [],
        "training": {
            "hidden_nodes": 8,
            "training_paths": 120,
            "seed": 5,
            "learning_rate": 2.0e-4,
            "batch_size": 32,
            "n_epochs": 2,
            "hedge_bond_maturities": [5.0],
        },
    }
    paper_cfg["shared_artifacts"] = {
        "target_premium_directory": str(tmp_path / "premium"),
        "exercise_policy_directory": str(tmp_path / "exercise"),
    }
    paper = run_hedging_experiment(
        target=target,
        hedge_instruments=[],
        strategy=build_strategy(paper_cfg["strategy"]),
        inner_model=build_inner_model(inner_model_config),
        outer_artifacts=artifacts,
        config=paper_cfg,
        output_dir=tmp_path / "paper",
    )

    np.testing.assert_allclose(no_hedge.path_results["target_premium"], paper.path_results["target_premium"])
    pd.testing.assert_series_equal(
        no_hedge.path_results["exercise_time_idx"],
        paper.path_results["exercise_time_idx"],
        check_names=False,
    )
    pd.testing.assert_series_equal(
        no_hedge.path_results["target_settlement_value"],
        paper.path_results["target_settlement_value"],
        check_names=False,
    )


def test_exercise_policy_artifact_rejects_mismatched_metadata(tmp_path: Path) -> None:
    config = _shared_artifact_config(tmp_path)
    artifacts = HullWhite1FOuterModel().generate_artifacts(config["outer_model"], tmp_path / "outer", mode="regenerate")
    target = build_instrument(config["target"])
    inner_model = build_inner_model(config["inner_model"])
    policy = build_hw_tree_exercise_policy_artifact(
        target=target,
        outer_artifacts=artifacts,
        inner_model=inner_model,
        metadata=_artifact_metadata(config, artifacts),
    )
    policy.save(tmp_path / "exercise")
    loaded = load_exercise_policy_artifact(tmp_path / "exercise")

    with pytest.raises(ValueError):
        loaded.validate(
            n_paths=config["outer_model"]["n_paths"],
            times=artifacts.times,
            target_hash="wrong",
        )
