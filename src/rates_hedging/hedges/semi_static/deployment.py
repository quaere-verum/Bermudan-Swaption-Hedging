"""Semi-static hedge deployment helpers."""

from __future__ import annotations

import numpy as np


def active_ladder_step_index(training_result, time: float) -> int | None:
    """Return the first ladder step whose exercise time is still in the future."""

    if training_result is None:
        return None
    for step_index, step in enumerate(training_result.portfolio_ladder):
        if float(time) < step.exercise_time - 1.0e-12:
            return step_index
    return None


def ladder_positions_for_step(
    *,
    n_paths: int,
    n_hedge_instruments: int,
    ladder_positions: np.ndarray | None,
    step_index: int | None,
) -> np.ndarray:
    """Broadcast a semi-static ladder row into a pathwise position matrix."""

    positions = np.zeros((int(n_paths), int(n_hedge_instruments)), dtype=np.float64)
    if step_index is None or ladder_positions is None or not ladder_positions.size:
        return positions
    positions[:, : ladder_positions.shape[1]] = ladder_positions[int(step_index)][None, :]
    return positions


def format_instrument_float(value: float) -> str:
    """Format a float for stable generated hedge instrument ids."""

    return f"{float(value):.10g}".replace("-", "m").replace(".", "p")


def __getattr__(name: str):
    if name == "PaperSemiStaticBondOptionStrategy":
        from rates_hedging.hedges.semi_static.paper import PaperSemiStaticBondOptionStrategy

        return PaperSemiStaticBondOptionStrategy
    raise AttributeError(name)


__all__ = [
    "PaperSemiStaticBondOptionStrategy",
    "active_ladder_step_index",
    "format_instrument_float",
    "ladder_positions_for_step",
]
