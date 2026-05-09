from __future__ import annotations

from typing import Mapping

import numpy as np

from rates_hedging.core.grids import time_grid
from rates_hedging.models.outer.base import OuterSimulationModel


class SimpleGaussianCurveOuterModel(OuterSimulationModel):
    """Lightweight Gaussian-factor outer model for curve scenarios."""

    name = "simple_gaussian_curve"

    def generate_paths(self, config: Mapping[str, object]) -> tuple:
        n_paths = int(config["n_paths"])
        grid_cfg = config["times"]
        times = time_grid(float(grid_cfg["start"]), float(grid_cfg["end"]), float(grid_cfg["dt"]))
        curve_node_times = np.asarray(config["curve_node_times"], dtype=np.float64)
        initial_zero_rates = np.asarray(config["initial_zero_rates"], dtype=np.float64)
        factor_vols = np.asarray(config.get("factor_vols", [0.005, 0.003, 0.002]), dtype=np.float64)
        factor_phi = np.asarray(
            config.get("factor_mean_reversion", [0.95, 0.97, 0.98]),
            dtype=np.float64,
        )
        seed = int(config.get("seed", 0))
        rng = np.random.default_rng(seed)

        n_times = times.shape[0]
        n_factors = factor_vols.shape[0]
        dt = np.diff(times, prepend=times[0])
        sqrt_dt = np.sqrt(np.maximum(dt, 0.0))

        level_loading = np.ones_like(curve_node_times)
        scaled = curve_node_times / max(curve_node_times[-1], 1.0e-12)
        slope_loading = scaled - scaled.mean()
        curvature_loading = -(scaled - 0.5) ** 2 + 0.25
        loadings = np.vstack([level_loading, slope_loading, curvature_loading])[:n_factors]

        factors = np.zeros((n_paths, n_times, n_factors), dtype=np.float64)
        for time_idx in range(1, n_times):
            noise = rng.standard_normal((n_paths, n_factors))
            factors[:, time_idx, :] = (
                factors[:, time_idx - 1, :] * factor_phi[None, :]
                + factor_vols[None, :] * sqrt_dt[time_idx] * noise
            )

        zero_rate_paths = initial_zero_rates[None, None, :] + np.einsum(
            "ptf,fn->ptn",
            factors,
            loadings,
        )

        short_rates = zero_rate_paths[:, :-1, 0]
        growth = np.exp(short_rates * np.diff(times)[None, :])
        cash_numeraire = np.ones((n_paths, n_times), dtype=np.float64)
        cash_numeraire[:, 1:] = np.cumprod(growth, axis=1)

        return (
            times,
            curve_node_times,
            zero_rate_paths,
            cash_numeraire,
            self.cube_from_config(config),
        )
