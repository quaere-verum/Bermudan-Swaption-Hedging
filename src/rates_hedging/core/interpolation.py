from __future__ import annotations

import numpy as np

from rates_hedging.core.arrays import (
    ensure_1d,
    ensure_matching_last_dim,
    flatten_leading_dims,
    restore_leading_dims,
)


def linear_interp_batch(
    values: np.ndarray,
    node_times: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    """
    Linearly interpolate batched term-structure values.

    Parameters
    ----------
    values:
        Array of shape `(..., n_nodes)`.
    node_times:
        Array of shape (n_nodes,).
    target_times:
        Array of shape (n_targets,).

    Returns
    -------
    np.ndarray
        Array of shape `(..., n_targets)`.

    Convention
    ----------
    Uses flat extrapolation outside the node range.
    """

    values_nd = ensure_matching_last_dim(values, name="values", expected=ensure_1d(node_times, name="node_times").shape[0])
    nodes_1d = ensure_1d(node_times, name="node_times")
    targets_1d = ensure_1d(target_times, name="target_times")
    values_2d, leading_shape = flatten_leading_dims(values_nd, name="values")
    n_targets = targets_1d.shape[0]
    if n_targets == 0:
        return np.empty(leading_shape + (0,), dtype=np.float64)

    clipped = np.clip(targets_1d, nodes_1d[0], nodes_1d[-1])
    upper = np.searchsorted(nodes_1d, clipped, side="left")
    upper = np.clip(upper, 1, nodes_1d.shape[0] - 1)
    lower = upper - 1

    left_times = nodes_1d[lower]
    right_times = nodes_1d[upper]
    denom = np.where(right_times > left_times, right_times - left_times, 1.0)
    weights = (clipped - left_times) / denom

    left_values = values_2d[:, lower]
    right_values = values_2d[:, upper]
    interpolated = left_values + (right_values - left_values) * weights[None, :]
    return restore_leading_dims(interpolated, leading_shape)
