from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange


@dataclass(frozen=True)
class HullWhiteTreeConfig:
    enabled: bool = True
    substeps_between_events: int = 2
    max_stddevs: float = 6.0
    max_nodes_per_time: int = 201
    cache_enabled: bool = True

    @classmethod
    def from_config(cls, config: dict | None) -> "HullWhiteTreeConfig":
        cfg = dict(config or {})
        return cls(
            enabled=bool(cfg.get("enabled", True)),
            substeps_between_events=int(cfg.get("substeps_between_events", 2)),
            max_stddevs=float(cfg.get("max_stddevs", 6.0)),
            max_nodes_per_time=int(cfg.get("max_nodes_per_time", 201)),
            cache_enabled=bool(cfg.get("cache_enabled", True)),
        )


@dataclass(frozen=True)
class HullWhiteTreeGrid:
    times: np.ndarray
    dt: np.ndarray
    event_times: np.ndarray

    def time_index(self, target_time: float) -> int:
        matches = np.where(np.isclose(self.times, float(target_time), atol=1.0e-10))[0]
        if matches.size == 0:
            raise ValueError(f"Tree time {target_time} is not on the tree grid.")
        return int(matches[0])


@njit(cache=True, parallel=True)
def _backward_induction_batch_numba(
    root_factors: np.ndarray,
    node_counts: np.ndarray,
    dt: np.ndarray,
    y_nodes: np.ndarray,
    decay_to_time: np.ndarray,
    alpha_by_state_time: np.ndarray,
    transition_mid_index: np.ndarray,
    transition_prob_down: np.ndarray,
    transition_prob_mid: np.ndarray,
    transition_prob_up: np.ndarray,
    exercise_mask: np.ndarray,
    exercise_values: np.ndarray,
) -> np.ndarray:
    n_states = root_factors.shape[0]
    n_times = node_counts.shape[0]
    max_nodes = y_nodes.shape[1]
    results = np.zeros(n_states, dtype=np.float64)

    for state_idx in prange(n_states):
        next_values = np.zeros(max_nodes, dtype=np.float64)
        current_values = np.zeros(max_nodes, dtype=np.float64)
        terminal_index = n_times - 1
        terminal_count = node_counts[terminal_index]
        if exercise_mask[terminal_index]:
            for node_idx in range(terminal_count):
                exercise = exercise_values[terminal_index, state_idx, node_idx]
                next_values[node_idx] = exercise if exercise > 0.0 else 0.0

        for time_idx in range(n_times - 2, -1, -1):
            current_count = node_counts[time_idx]
            for node_idx in range(current_count):
                short_rate = (
                    decay_to_time[time_idx] * root_factors[state_idx]
                    + y_nodes[time_idx, node_idx]
                    + alpha_by_state_time[state_idx, time_idx]
                )
                mid = transition_mid_index[time_idx, node_idx]
                continuation = np.exp(-short_rate * dt[time_idx]) * (
                    transition_prob_down[time_idx, node_idx] * next_values[mid - 1]
                    + transition_prob_mid[time_idx, node_idx] * next_values[mid]
                    + transition_prob_up[time_idx, node_idx] * next_values[mid + 1]
                )
                if exercise_mask[time_idx]:
                    exercise = exercise_values[time_idx, state_idx, node_idx]
                    if exercise > continuation and exercise > 0.0:
                        current_values[node_idx] = exercise
                    else:
                        current_values[node_idx] = continuation
                else:
                    current_values[node_idx] = continuation

            for node_idx in range(current_count, max_nodes):
                current_values[node_idx] = 0.0

            tmp = next_values
            next_values = current_values
            current_values = tmp

        results[state_idx] = next_values[0]
    return results


class HullWhiteTrinomialTree:
    """Root-independent trinomial tree for the zero-initial OU factor component."""

    def __init__(
        self,
        *,
        mean_reversion: float,
        volatility: float,
        valuation_time: float,
        grid: HullWhiteTreeGrid,
        config: HullWhiteTreeConfig,
        sigma_by_step: np.ndarray | None = None,
    ) -> None:
        self.mean_reversion = float(mean_reversion)
        self.volatility = float(volatility)
        self.valuation_time = float(valuation_time)
        self.grid = grid
        self.config = config
        self.sigma_by_step = self._prepare_sigma_by_step(sigma_by_step)
        self.node_counts: np.ndarray | None = None
        self.y_nodes: np.ndarray | None = None
        self.decay_to_time: np.ndarray | None = None
        self.alpha_by_time: np.ndarray | None = None
        self.total_variance_by_time: np.ndarray | None = None
        self.transition_mid_index: np.ndarray | None = None
        self.transition_prob_down: np.ndarray | None = None
        self.transition_prob_mid: np.ndarray | None = None
        self.transition_prob_up: np.ndarray | None = None
        self._build()

    def _prepare_sigma_by_step(self, sigma_by_step: np.ndarray | None) -> np.ndarray:
        n_steps = self.grid.dt.shape[0]
        if sigma_by_step is None:
            return np.full(n_steps, self.volatility, dtype=np.float64)
        sigma = np.asarray(sigma_by_step, dtype=np.float64)
        if sigma.shape != (n_steps,):
            raise ValueError(f"sigma_by_step shape {sigma.shape} must be ({n_steps},).")
        return sigma

    def _step_variance(self, dt: float, step_index: int) -> float:
        if dt <= 0.0:
            return 0.0
        a = self.mean_reversion
        sigma = float(self.sigma_by_step[step_index])
        if abs(a) < 1.0e-12:
            return sigma**2 * dt
        return sigma**2 * (1.0 - np.exp(-2.0 * a * dt)) / (2.0 * a)

    def _total_std(self, time_index: int) -> float:
        if self.total_variance_by_time is None or time_index <= 0:
            return 0.0
        return float(np.sqrt(max(self.total_variance_by_time[time_index], 0.0)))

    def _level_half_width(self, *, time_index: int, spacing: float) -> int:
        if time_index == 0:
            return 0
        max_half_width = max((self.config.max_nodes_per_time - 1) // 2, 1)
        if spacing <= 1.0e-14:
            return min(time_index, max_half_width)
        std_based = int(np.ceil(self.config.max_stddevs * self._total_std(time_index) / spacing)) + 1
        return max(1, min(time_index, std_based, max_half_width))

    def _build(self) -> None:
        n_times = self.grid.times.shape[0]
        node_counts = np.zeros(n_times, dtype=np.int64)
        node_counts[0] = 1
        spacings = np.zeros(n_times, dtype=np.float64)
        total_variance_by_time = np.zeros(n_times, dtype=np.float64)
        for step_idx in range(n_times - 1):
            step_var = self._step_variance(float(self.grid.dt[step_idx]), step_idx)
            decay_sq = np.exp(-2.0 * self.mean_reversion * float(self.grid.dt[step_idx]))
            total_variance_by_time[step_idx + 1] = total_variance_by_time[step_idx] * decay_sq + step_var
        self.total_variance_by_time = total_variance_by_time

        for time_idx in range(1, n_times):
            step_var = self._step_variance(float(self.grid.dt[time_idx - 1]), time_idx - 1)
            spacings[time_idx] = np.sqrt(max(3.0 * step_var, 1.0e-16))
            half_width = self._level_half_width(time_index=time_idx, spacing=spacings[time_idx])
            node_counts[time_idx] = 2 * half_width + 1

        max_nodes = int(node_counts.max())
        y_nodes = np.zeros((n_times, max_nodes), dtype=np.float64)
        transition_mid_index = np.zeros((n_times - 1, max_nodes), dtype=np.int64)
        transition_prob_down = np.zeros((n_times - 1, max_nodes), dtype=np.float64)
        transition_prob_mid = np.zeros((n_times - 1, max_nodes), dtype=np.float64)
        transition_prob_up = np.zeros((n_times - 1, max_nodes), dtype=np.float64)

        for time_idx in range(1, n_times):
            half_width = (node_counts[time_idx] - 1) // 2
            level_indices = np.arange(-half_width, half_width + 1, dtype=np.float64)
            y_nodes[time_idx, : node_counts[time_idx]] = level_indices * spacings[time_idx]

        for step_idx in range(n_times - 1):
            current_count = int(node_counts[step_idx])
            next_count = int(node_counts[step_idx + 1])
            next_half_width = (next_count - 1) // 2
            current_y = y_nodes[step_idx, :current_count]
            spacing_next = spacings[step_idx + 1]
            mean_multiplier = np.exp(-self.mean_reversion * float(self.grid.dt[step_idx]))
            conditional_mean = current_y * mean_multiplier
            center_index = np.rint(conditional_mean / spacing_next).astype(np.int64)
            center_index = np.clip(center_index, -next_half_width + 1, next_half_width - 1)
            centered_mean = conditional_mean - center_index.astype(np.float64) * spacing_next
            step_var = self._step_variance(float(self.grid.dt[step_idx]), step_idx)
            variance_ratio = (step_var + centered_mean**2) / max(spacing_next**2, 1.0e-16)
            p_up = 0.5 * (variance_ratio + centered_mean / spacing_next)
            p_down = 0.5 * (variance_ratio - centered_mean / spacing_next)
            p_mid = 1.0 - variance_ratio

            probs = np.column_stack([p_down, p_mid, p_up])
            probs = np.clip(probs, 0.0, None)
            row_sum = probs.sum(axis=1, keepdims=True)
            probs = np.divide(probs, row_sum, out=np.zeros_like(probs), where=row_sum > 1.0e-14)

            transition_mid_index[step_idx, :current_count] = center_index + next_half_width
            transition_prob_down[step_idx, :current_count] = probs[:, 0]
            transition_prob_mid[step_idx, :current_count] = probs[:, 1]
            transition_prob_up[step_idx, :current_count] = probs[:, 2]

        self.node_counts = node_counts
        self.y_nodes = y_nodes
        self.decay_to_time = np.exp(-self.mean_reversion * np.maximum(self.grid.times - self.valuation_time, 0.0))
        self.transition_mid_index = transition_mid_index
        self.transition_prob_down = transition_prob_down
        self.transition_prob_mid = transition_prob_mid
        self.transition_prob_up = transition_prob_up

    def set_alpha(self, alpha_by_time: np.ndarray) -> None:
        alpha = np.asarray(alpha_by_time, dtype=np.float64)
        if alpha.shape != self.grid.times.shape:
            raise ValueError(f"alpha_by_time shape {alpha.shape} must match tree times {self.grid.times.shape}.")
        self.alpha_by_time = alpha

    def factor_nodes_batch(
        self,
        *,
        root_factors: np.ndarray,
        time_index: int,
    ) -> np.ndarray:
        if self.y_nodes is None or self.node_counts is None or self.decay_to_time is None:
            raise ValueError("Tree has not been built.")
        factors = np.asarray(root_factors, dtype=np.float64).reshape(-1)
        node_count = int(self.node_counts[time_index])
        return factors[:, None] * self.decay_to_time[time_index] + self.y_nodes[time_index, :node_count][None, :]

    def backward_induction_batch(
        self,
        *,
        root_factors: np.ndarray,
        exercise_values: np.ndarray,
        exercise_indices: set[int],
        alpha_by_state_time: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.node_counts is None or self.y_nodes is None:
            raise ValueError("Tree has not been built.")

        n_times = self.grid.times.shape[0]
        n_states = np.asarray(root_factors, dtype=np.float64).reshape(-1).shape[0]
        max_nodes = self.y_nodes.shape[1]
        if alpha_by_state_time is None:
            if self.alpha_by_time is None:
                raise ValueError("Pass alpha_by_state_time or call set_alpha before running backward induction.")
            alpha_array = np.broadcast_to(self.alpha_by_time[None, :], (n_states, n_times))
        else:
            alpha_array = np.asarray(alpha_by_state_time, dtype=np.float64)
            if alpha_array.ndim == 1:
                alpha_array = np.broadcast_to(alpha_array[None, :], (n_states, n_times))
            if alpha_array.shape != (n_states, n_times):
                raise ValueError(f"alpha_by_state_time shape {alpha_array.shape} must be ({n_states}, {n_times}).")
        exercise_values_array = np.asarray(exercise_values, dtype=np.float64)
        if exercise_values_array.shape != (n_times, n_states, max_nodes):
            raise ValueError(
                f"exercise_values shape {exercise_values_array.shape} must be "
                f"({n_times}, {n_states}, {max_nodes})."
            )
        exercise_mask = np.zeros(n_times, dtype=np.bool_)
        for index in exercise_indices:
            exercise_mask[int(index)] = True

        return _backward_induction_batch_numba(
            np.asarray(root_factors, dtype=np.float64).reshape(-1),
            self.node_counts,
            self.grid.dt,
            self.y_nodes,
            self.decay_to_time,
            np.ascontiguousarray(alpha_array, dtype=np.float64),
            self.transition_mid_index,
            self.transition_prob_down,
            self.transition_prob_mid,
            self.transition_prob_up,
            exercise_mask,
            exercise_values_array,
        )


def build_event_grid(
    *,
    valuation_time: float,
    pricing_horizon: float,
    instrument_event_times: np.ndarray,
    substeps_between_events: int,
) -> HullWhiteTreeGrid:
    events = np.unique(
        np.concatenate(
            [
                np.asarray([valuation_time, pricing_horizon], dtype=np.float64),
                np.asarray(instrument_event_times, dtype=np.float64),
            ]
        )
    )
    events = events[events >= valuation_time - 1.0e-12]
    events = events[events <= pricing_horizon + 1.0e-12]
    events.sort()

    grid_times = [float(events[0])]
    substeps = max(int(substeps_between_events), 0)
    for start, end in zip(events[:-1], events[1:], strict=True):
        if end <= start + 1.0e-12:
            continue
        segment = np.linspace(float(start), float(end), substeps + 2, dtype=np.float64)
        grid_times.extend(segment[1:].tolist())

    times = np.asarray(grid_times, dtype=np.float64)
    return HullWhiteTreeGrid(
        times=times,
        dt=np.diff(times),
        event_times=events,
    )
