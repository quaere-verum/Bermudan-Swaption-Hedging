from __future__ import annotations

import numpy as np


def time_grid(start: float, end: float, dt: float) -> np.ndarray:
    """Create an inclusive regular time grid."""

    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    n_steps = int(round((end - start) / dt))
    grid = start + np.arange(n_steps + 1, dtype=np.float64) * dt
    if not np.isclose(grid[-1], end):
        grid = np.append(grid, float(end))
    return grid


def regular_schedule(start: float, end: float, frequency: float) -> np.ndarray:
    """Create an inclusive payment schedule between start and end."""

    if frequency <= 0.0:
        raise ValueError("frequency must be positive.")
    schedule = [float(start)]
    current = float(start)
    while current + frequency < end - 1.0e-12:
        current += frequency
        schedule.append(current)
    schedule.append(float(end))
    return np.asarray(schedule, dtype=np.float64)
