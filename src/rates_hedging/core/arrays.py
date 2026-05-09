from __future__ import annotations

import numpy as np


def as_float_array(values: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray:
    """Return a contiguous 1D float64 array."""

    array = np.asarray(values, dtype=np.float64)
    return np.ascontiguousarray(array)


def ensure_1d(array: np.ndarray, *, name: str) -> np.ndarray:
    """Validate that an array is one-dimensional."""

    if array.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {array.shape}.")
    return np.ascontiguousarray(array, dtype=np.float64)


def ensure_2d(array: np.ndarray, *, name: str) -> np.ndarray:
    """Validate that an array is two-dimensional."""

    if array.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {array.shape}.")
    return np.ascontiguousarray(array, dtype=np.float64)


def ensure_ndim_at_least(array: np.ndarray, *, name: str, ndim: int) -> np.ndarray:
    """Validate that an array has at least the requested number of dimensions."""

    if array.ndim < ndim:
        raise ValueError(f"{name} must have at least {ndim} dimensions, got shape {array.shape}.")
    return np.ascontiguousarray(array, dtype=np.float64)


def ensure_matching_last_dim(array: np.ndarray, *, name: str, expected: int) -> np.ndarray:
    """Validate the last dimension length of an array."""

    validated = ensure_ndim_at_least(np.asarray(array, dtype=np.float64), name=name, ndim=1)
    if validated.shape[-1] != expected:
        raise ValueError(f"{name} last dimension must be {expected}, got shape {validated.shape}.")
    return validated


def flatten_leading_dims(array: np.ndarray, *, name: str) -> tuple[np.ndarray, tuple[int, ...]]:
    """Flatten all but the last dimension of an array."""

    validated = ensure_ndim_at_least(np.asarray(array, dtype=np.float64), name=name, ndim=1)
    leading_shape = validated.shape[:-1]
    return validated.reshape(-1, validated.shape[-1]), leading_shape


def restore_leading_dims(array: np.ndarray, leading_shape: tuple[int, ...]) -> np.ndarray:
    """Restore a flattened array to its original leading dimensions."""

    validated = np.asarray(array, dtype=np.float64)
    if not leading_shape:
        return np.ascontiguousarray(validated.reshape(validated.shape[-1:]), dtype=np.float64)
    return np.ascontiguousarray(validated.reshape(leading_shape + validated.shape[1:]), dtype=np.float64)
