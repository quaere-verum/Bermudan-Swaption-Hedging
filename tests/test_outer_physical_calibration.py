from __future__ import annotations

import numpy as np

from rates_hedging.core.artifacts import load_artifacts
from rates_hedging.core.swaption_cube import GridNormalSwaptionCube
from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel
from rates_hedging.models.outer.swap_market_bergomi import SwapMarketBergomiOuterModel


def _market_data() -> dict:
    return {
        "curve": {
            "node_times": [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0],
            "zero_rates": [0.025, 0.026, 0.027, 0.028, 0.029, 0.03, 0.031, 0.032],
        },
        "swaption_surface": {
            "type": "grid_normal",
            "expiries": [1.0, 2.0, 3.0, 4.0],
            "tenors": [1.0, 2.0, 3.0, 4.0],
            "normal_vols": [
                [0.008, 0.009, 0.010, 0.011],
                [0.009, 0.010, 0.011, 0.012],
                [0.010, 0.011, 0.012, 0.013],
                [0.011, 0.012, 0.013, 0.014],
            ],
        },
    }


def test_grid_normal_swaption_cube_interpolates_and_roundtrips() -> None:
    cube = GridNormalSwaptionCube(
        expiries=np.asarray([1.0, 3.0]),
        tenors=np.asarray([2.0, 4.0]),
        normal_vols=np.asarray([[0.01, 0.02], [0.03, 0.05]]),
    )

    np.testing.assert_allclose(cube.normal_vol(2.0, 3.0), 0.0275)
    roundtrip = GridNormalSwaptionCube.from_metadata(cube.to_metadata())
    np.testing.assert_allclose(roundtrip.normal_vols, cube.normal_vols)


def test_hw_outer_uses_physical_drift_and_surface_calibrated_volatility() -> None:
    market_data = _market_data()
    config = {
        "scenario_id": "hw_physical_test",
        "n_paths": 3,
        "seed": 123,
        "times": {"start": 0.0, "end": 1.0, "dt": 1.0},
        "market_data": market_data,
        "mean_reversion": 0.5,
        "measure": "physical",
        "physical_drift": {"long_run_factor_mean": 0.02, "market_price_of_risk": 0.0},
        "calibration": {"fit_volatility": True},
    }

    generated = HullWhite1FOuterModel().generate_paths(config)
    factor_paths = generated[5]
    params = generated[7]
    surface_vols = np.asarray(market_data["swaption_surface"]["normal_vols"], dtype=np.float64)

    np.testing.assert_allclose(generated[1], market_data["curve"]["node_times"])
    assert params["measure"] == "physical"
    np.testing.assert_allclose(params["calibration"]["volatility"], np.sqrt(np.mean(surface_vols**2)))
    assert factor_paths.shape == (3, 2, 1)


def test_hw_outer_rejects_non_physical_measure() -> None:
    config = {
        "scenario_id": "hw_bad_measure",
        "n_paths": 1,
        "seed": 1,
        "times": {"start": 0.0, "end": 1.0, "dt": 1.0},
        "curve_node_times": [1.0, 2.0],
        "initial_zero_rates": [0.03, 0.03],
        "mean_reversion": 0.1,
        "volatility": 0.01,
        "measure": "risk_neutral",
    }

    try:
        HullWhite1FOuterModel().generate_paths(config)
    except ValueError as exc:
        assert "physical" in str(exc)
        return
    raise AssertionError("Expected non-physical HW outer measure to be rejected.")


def test_smbm_outer_calibrates_initial_variances_from_swaption_surface() -> None:
    market_data = _market_data()
    config = {
        "scenario_id": "smbm_surface_test",
        "n_paths": 2,
        "seed": 321,
        "times": {"start": 0.0, "end": 1.0, "dt": 1.0},
        "market_data": market_data,
        "coterminal_expiries": [1.0, 2.0, 3.0, 4.0],
        "terminal_maturity": 5.0,
        "payment_frequency": 1.0,
        "vol_of_vol": [0.0] * 4,
        "variance_mean_reversion": [1.0] * 4,
        "rate_vol_scales": [1.0] * 4,
        "rate_correlation_decay": 4.0,
        "variance_correlation_decay": 4.0,
        "rate_variance_correlation": -0.3,
        "variance_floor": 0.0,
        "measure": "physical",
        "physical_drift": {"swap_rate_drift": [0.0] * 4, "variance_factor_drift": [0.0] * 4},
    }

    generated = SwapMarketBergomiOuterModel().generate_paths(config)
    variances = generated[9]
    params = generated[7]
    surface = GridNormalSwaptionCube.from_metadata(market_data["swaption_surface"])
    expected = np.asarray(
        [surface.normal_vol(expiry, 5.0 - expiry) ** 2 for expiry in config["coterminal_expiries"]],
        dtype=np.float64,
    )

    np.testing.assert_allclose(variances[:, 0, :], np.broadcast_to(expected[None, :], variances[:, 0, :].shape))
    assert params["measure"] == "physical"
    assert params["calibration"]["initial_variance_method"] == "swaption_surface_normal_vol_squared"
    assert params["funding"]["type"] == "pathwise_synthetic_short_rate"


def test_smbm_artifacts_roundtrip_grid_surface_metadata(tmp_path) -> None:
    market_data = _market_data()
    config = {
        "scenario_id": "smbm_grid_artifact",
        "n_paths": 1,
        "seed": 1,
        "times": {"start": 0.0, "end": 1.0, "dt": 1.0},
        "market_data": market_data,
        "coterminal_expiries": [1.0, 2.0, 3.0, 4.0],
        "terminal_maturity": 5.0,
        "payment_frequency": 1.0,
        "initial_variances": [0.0001] * 4,
        "vol_of_vol": [0.0] * 4,
        "variance_mean_reversion": [1.0] * 4,
        "rate_vol_scales": [1.0] * 4,
        "rate_correlation_decay": 4.0,
        "variance_correlation_decay": 4.0,
        "rate_variance_correlation": -0.3,
        "measure": "physical",
    }

    SwapMarketBergomiOuterModel().generate_artifacts(config, tmp_path / "artifacts", mode="regenerate")
    loaded = load_artifacts(tmp_path / "artifacts")

    assert isinstance(loaded.swaption_cube, GridNormalSwaptionCube)
    np.testing.assert_allclose(
        loaded.swaption_cube.normal_vols,
        np.asarray(market_data["swaption_surface"]["normal_vols"], dtype=np.float64),
    )


def test_smbm_outer_rejects_non_physical_measure() -> None:
    config = {
        "scenario_id": "smbm_bad_measure",
        "n_paths": 1,
        "seed": 1,
        "times": {"start": 0.0, "end": 1.0, "dt": 1.0},
        "market_data": _market_data(),
        "coterminal_expiries": [1.0, 2.0, 3.0, 4.0],
        "terminal_maturity": 5.0,
        "payment_frequency": 1.0,
        "initial_variances": [0.0001] * 4,
        "vol_of_vol": [0.0] * 4,
        "variance_mean_reversion": [1.0] * 4,
        "rate_vol_scales": [1.0] * 4,
        "rate_correlation_decay": 4.0,
        "variance_correlation_decay": 4.0,
        "rate_variance_correlation": -0.3,
        "measure": "terminal",
    }

    try:
        SwapMarketBergomiOuterModel().generate_paths(config)
    except ValueError as exc:
        assert "physical" in str(exc)
        return
    raise AssertionError("Expected non-physical SMBM outer measure to be rejected.")
