"""Semi-static training and ladder diagnostics helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SemiStaticFitDiagnostics:
    """Fit-quality and boundary-weighting diagnostics for one semi-static stage."""

    step_index: int
    exercise_time: float
    start_time: float
    mae: float
    mse: float
    initial_mse: float
    n_samples: int
    n_hidden: int
    n_epochs: int
    batch_size: int
    learning_rate: float
    feature_means: np.ndarray
    feature_stds: np.ndarray
    target_std: float
    boundary_weighting_used: bool = False
    weight_min: float = 1.0
    weight_mean: float = 1.0
    weight_max: float = 1.0
    effective_sample_size: float = 0.0
    fraction_weight_gt_2: float = 0.0
    fraction_weight_gt_5: float = 0.0
    unweighted_train_mse: float = np.nan
    weighted_train_mse: float = np.nan
    unweighted_validation_mse: float = np.nan
    weighted_validation_mse: float = np.nan
    near_boundary_validation_mse: float = np.nan
    boundary_eta: float = np.nan
    lambda_boundary: float = 0.0
    validation_fraction: float = 0.0


def compute_boundary_weights(
    continuation_values: np.ndarray,
    exercise_values: np.ndarray,
    lambda_boundary: float,
    eta_boundary: float,
    max_weight: float | None = None,
    *,
    normalize: bool = True,
) -> np.ndarray:
    """
    Compute exercise-boundary sample weights.

    Formula
    -------
    ``w = 1 + lambda_boundary * exp(-abs(C - h) / eta_boundary)``.

    Parameters
    ----------
    continuation_values, exercise_values:
        Arrays of shape ``(n_samples,)``.
    eta_boundary:
        Positive PnL scale controlling boundary width.
    max_weight:
        Optional cap applied before normalization.
    normalize:
        If true, rescale weights to mean one.
    """

    if eta_boundary <= 0.0:
        raise ValueError("boundary_weighting.eta_boundary must be positive.")
    continuation = np.asarray(continuation_values, dtype=np.float64)
    exercise = np.asarray(exercise_values, dtype=np.float64)
    if continuation.shape != exercise.shape:
        raise ValueError(
            f"continuation_values shape {continuation.shape} does not match exercise_values shape {exercise.shape}."
        )
    weights = 1.0 + float(lambda_boundary) * np.exp(-np.abs(continuation - exercise) / float(eta_boundary))
    if max_weight is not None:
        weights = np.minimum(weights, float(max_weight))
    weights = np.where(np.isfinite(weights), weights, 1.0)
    if normalize:
        mean = float(np.mean(weights))
        if mean > 0.0:
            weights = weights / mean
    return np.asarray(weights, dtype=np.float64)


def weighted_mse(errors: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Compute weighted mean squared error, falling back to unweighted MSE."""

    if errors.size == 0:
        return float("nan")
    if weights is None:
        return float(np.mean(errors * errors))
    w = np.asarray(weights, dtype=np.float64)
    denom = float(np.sum(w))
    if denom <= 0.0:
        return float(np.mean(errors * errors))
    return float(np.sum(w * errors * errors) / denom)


def weight_summary(weights: np.ndarray) -> dict[str, float]:
    """Summarize sample weights for training diagnostics."""

    w = np.asarray(weights, dtype=np.float64)
    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w * w))
    return {
        "weight_min": float(np.min(w)),
        "weight_mean": float(np.mean(w)),
        "weight_max": float(np.max(w)),
        "effective_sample_size": float(sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0,
        "fraction_weight_gt_2": float(np.mean(w > 2.0)),
        "fraction_weight_gt_5": float(np.mean(w > 5.0)),
    }


def __getattr__(name: str):
    if name == "BermudanTrainingResult":
        from rates_hedging.hedges.semi_static.training import BermudanTrainingResult

        return BermudanTrainingResult
    raise AttributeError(name)


__all__ = [
    "BermudanTrainingResult",
    "SemiStaticFitDiagnostics",
    "compute_boundary_weights",
    "weighted_mse",
    "weight_summary",
]
