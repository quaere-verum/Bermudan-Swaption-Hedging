from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from rates_hedging.core.grids import time_grid
from rates_hedging.models.inner.hull_white_1f import HullWhite1FInnerModel
from rates_hedging.models.outer.base import OuterSimulationModel


class HullWhite1FOuterModel(OuterSimulationModel):
    """One-factor Hull-White outer model storing physical-measure factor paths."""

    name = "hull_white_1f"

    def generate_paths(self, config: Mapping[str, Any]) -> tuple:
        n_paths = int(config["n_paths"])
        seed = int(config.get("seed", 0))
        grid_cfg = config["times"]
        times = time_grid(float(grid_cfg["start"]), float(grid_cfg["end"]), float(grid_cfg["dt"]))
        curve_node_times, initial_zero_rates = self.curve_from_config(config)
        mean_reversion = float(config["mean_reversion"])
        cube = self.cube_from_config(config)
        calibration_config = dict(config.get("calibration", {}))
        volatility = self._calibrated_volatility(config, cube)
        measure = str(config.get("measure", "physical")).lower()
        if measure != "physical":
            raise ValueError("HullWhite1FOuterModel now supports physical outer dynamics only.")
        physical_drift_config = dict(config.get("physical_drift", {}))
        long_run_factor_mean = float(physical_drift_config.get("long_run_factor_mean", 0.0))
        market_price_of_risk = float(physical_drift_config.get("market_price_of_risk", 0.0))

        model = HullWhite1FInnerModel(
            mean_reversion=mean_reversion,
            volatility=volatility,
            initial_curve_node_times=curve_node_times,
            initial_zero_rates=initial_zero_rates,
        )

        rng = np.random.default_rng(seed)
        factor_paths = np.zeros((n_paths, times.shape[0], 1), dtype=np.float64)
        for time_idx in range(1, times.shape[0]):
            delta = float(times[time_idx] - times[time_idx - 1])
            previous = factor_paths[:, time_idx - 1, 0]
            if abs(mean_reversion) < 1.0e-12:
                mean = previous + volatility * market_price_of_risk * delta
                variance = volatility**2 * delta
            else:
                decay = np.exp(-mean_reversion * delta)
                physical_mean = long_run_factor_mean + volatility * market_price_of_risk / mean_reversion
                mean = physical_mean + (previous - physical_mean) * decay
                variance = volatility**2 * (1.0 - np.exp(-2.0 * mean_reversion * delta)) / (2.0 * mean_reversion)
            factor_paths[:, time_idx, 0] = mean + np.sqrt(max(variance, 0.0)) * rng.standard_normal(n_paths)

        zero_rate_paths = np.empty((n_paths, times.shape[0], curve_node_times.shape[0]), dtype=np.float64)
        cash_numeraire = np.ones((n_paths, times.shape[0]), dtype=np.float64)
        for time_idx, time in enumerate(times):
            zero_rate_paths[:, time_idx, :] = model.zero_rates_from_factor_values(
                valuation_time=float(time),
                factor_values=factor_paths[:, time_idx, :],
                curve_node_times=curve_node_times,
            )
            if time_idx == 0:
                continue
            short_rate = model.short_rate_from_factors(
                float(times[time_idx - 1]),
                factor_paths[:, time_idx - 1, :],
            )
            delta = float(times[time_idx] - times[time_idx - 1])
            cash_numeraire[:, time_idx] = cash_numeraire[:, time_idx - 1] * np.exp(short_rate * delta)

        model_params = dict(model.model_params)
        model_params.update(
            {
                "measure": "physical",
                "physical_drift": {
                    "type": "ou_factor",
                    "long_run_factor_mean": long_run_factor_mean,
                    "market_price_of_risk": market_price_of_risk,
                },
                "calibration": {
                    "curve_source": "market_data.curve" if "market_data" in config else "top_level_curve",
                    "swaption_surface_source": self._surface_source(config),
                    "volatility_method": calibration_config.get(
                        "volatility_method",
                        "configured" if "volatility" in config else "representative_normal_vol",
                    ),
                    "volatility": volatility,
                },
            }
        )

        return (
            times,
            curve_node_times,
            zero_rate_paths,
            cash_numeraire,
            cube,
            factor_paths,
            self.name,
            model_params,
        )

    def _calibrated_volatility(self, config: Mapping[str, Any], cube) -> float:
        calibration_config = dict(config.get("calibration", {}))
        if "volatility" in config and not bool(calibration_config.get("fit_volatility", False)):
            return float(config["volatility"])
        fallback = float(config.get("volatility", 0.01))
        multiplier = float(calibration_config.get("volatility_multiplier", 1.0))
        return multiplier * self.representative_normal_vol(cube, fallback=fallback)

    @staticmethod
    def _surface_source(config: Mapping[str, Any]) -> str | None:
        market_data = config.get("market_data", {})
        if isinstance(market_data, Mapping) and market_data.get("swaption_surface") is not None:
            return "market_data.swaption_surface"
        if config.get("swaption_surface") is not None:
            return "swaption_surface"
        if config.get("swaption_cube") is not None:
            return "swaption_cube"
        return None
