from __future__ import annotations

from pathlib import Path

import numpy as np

from rates_hedging.core.artifacts import export_market_states_parquet
from rates_hedging.models.outer.gaussian_curve import SimpleGaussianCurveOuterModel


def base_config() -> dict:
    return {
        "name": "simple_gaussian_curve",
        "scenario_id": "test_case",
        "n_paths": 32,
        "seed": 123,
        "times": {"start": 0.0, "end": 1.0, "dt": 0.25},
        "curve_node_times": [0.25, 0.5, 1.0, 2.0],
        "initial_zero_rates": [0.02, 0.022, 0.024, 0.026],
        "factor_vols": [0.005, 0.003, 0.002],
        "factor_mean_reversion": [0.95, 0.97, 0.98],
        "swaption_cube": {"type": "constant_normal", "normal_vol": 0.005},
    }


def test_artifacts_can_be_loaded_after_generation(tmp_path: Path) -> None:
    model = SimpleGaussianCurveOuterModel()
    directory = tmp_path / "artifacts"
    artifacts = model.generate_artifacts(base_config(), directory)
    loaded = model.load_artifacts(directory)
    np.testing.assert_allclose(artifacts.zero_rate_paths, loaded.zero_rate_paths)


def test_same_seed_and_config_produce_same_arrays(tmp_path: Path) -> None:
    model = SimpleGaussianCurveOuterModel()
    config = base_config()
    first = model.generate_artifacts(config, tmp_path / "a", mode="regenerate")
    second = model.generate_artifacts(config, tmp_path / "b", mode="regenerate")
    np.testing.assert_allclose(first.zero_rate_paths, second.zero_rate_paths)
    np.testing.assert_allclose(first.cash_numeraire, second.cash_numeraire)


def test_different_config_hash_triggers_error_if_requested(tmp_path: Path) -> None:
    model = SimpleGaussianCurveOuterModel()
    directory = tmp_path / "artifacts"
    model.generate_artifacts(base_config(), directory, mode="regenerate")
    incompatible = base_config()
    incompatible["seed"] = 999
    try:
        model.generate_artifacts(incompatible, directory, mode="error_if_incompatible")
    except ValueError:
        return
    raise AssertionError("Expected incompatible artifacts to raise ValueError.")


def test_two_loads_receive_identical_paths(tmp_path: Path) -> None:
    model = SimpleGaussianCurveOuterModel()
    directory = tmp_path / "artifacts"
    generated = model.generate_artifacts(base_config(), directory, mode="regenerate")
    first = model.load_artifacts(directory)
    second = model.load_artifacts(directory)
    np.testing.assert_allclose(first.zero_rate_paths, second.zero_rate_paths)
    np.testing.assert_allclose(generated.zero_rate_paths, first.zero_rate_paths)


def test_market_states_are_exported_to_parquet(tmp_path: Path) -> None:
    model = SimpleGaussianCurveOuterModel()
    artifacts = model.generate_artifacts(base_config(), tmp_path / "artifacts", mode="regenerate")
    destination = export_market_states_parquet(artifacts, tmp_path / "artifact_log" / "market_states.parquet")

    assert destination.exists()
