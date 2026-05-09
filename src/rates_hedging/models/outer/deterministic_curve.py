from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from rates_hedging.core.grids import time_grid
from rates_hedging.models.outer.base import OuterSimulationModel


class DeterministicCurveOuterModel(OuterSimulationModel):
    """Outer model with identical curves across paths and times."""

    name = "deterministic_curve"

    def generate_paths(self, config: Mapping[str, Any]) -> tuple:
        n_paths = int(config["n_paths"])
        grid_cfg = config["times"]
        times = time_grid(float(grid_cfg["start"]), float(grid_cfg["end"]), float(grid_cfg["dt"]))
        curve_node_times = np.asarray(config["curve_node_times"], dtype=np.float64)
        initial_zero_rates = np.asarray(config["initial_zero_rates"], dtype=np.float64)

        zero_rate_paths = np.broadcast_to(
            initial_zero_rates[None, None, :],
            (n_paths, times.shape[0], curve_node_times.shape[0]),
        ).copy()

        short_rate = initial_zero_rates[0]
        cash_numeraire = np.ones((n_paths, times.shape[0]), dtype=np.float64)
        if times.shape[0] > 1:
            dt = np.diff(times)
            growth = np.exp(short_rate * dt)
            cash_numeraire[:, 1:] = np.cumprod(np.broadcast_to(growth, (n_paths, dt.shape[0])), axis=1)

        return (
            times,
            curve_node_times,
            zero_rate_paths,
            cash_numeraire,
            self.cube_from_config(config),
        )
