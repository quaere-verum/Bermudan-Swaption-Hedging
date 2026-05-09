from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class OverlaySolveDiagnostics:
    """Diagnostics for a single pathwise overlay solve."""

    path_id: int
    time: float
    active_instrument_ids: tuple[str, ...]
    pruned_instrument_ids: tuple[str, ...]
    active_instrument_count: int
    effective_rank: int
    ridge_used: float
    condition_ratio: float
    scaled_residual_norm: float
    post_fit_scaled_residual_norm: float
    solution_norm: float

    def to_record(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            "time": self.time,
            "active_instrument_ids": json.dumps(list(self.active_instrument_ids)),
            "pruned_instrument_ids": json.dumps(list(self.pruned_instrument_ids)),
            "active_instrument_count": self.active_instrument_count,
            "effective_rank": self.effective_rank,
            "ridge_used": self.ridge_used,
            "condition_ratio": self.condition_ratio,
            "scaled_residual_norm": self.scaled_residual_norm,
            "post_fit_scaled_residual_norm": self.post_fit_scaled_residual_norm,
            "solution_norm": self.solution_norm,
        }


def active_overlay_mask(
    *,
    end_times: np.ndarray,
    time: float,
    exposure_norm: np.ndarray,
    mtm_abs: np.ndarray | None = None,
    min_time_to_maturity: float = 1.0 / 365.0,
    exposure_norm_floor: float = 1.0e-8,
    mtm_floor: float = 1.0e-8,
) -> np.ndarray:
    """Select live overlay instruments with meaningful exposure mass.

    Instruments are kept if they are still live and have either a meaningful
    scaled exposure norm or a meaningful mark-to-market. This drops dead or
    numerically irrelevant instruments while preserving live hedges.
    """

    end_times_array = np.asarray(end_times, dtype=np.float64)
    exposure_norm_array = np.asarray(exposure_norm, dtype=np.float64)
    time_to_maturity = end_times_array - float(time)
    live_mask = np.isfinite(end_times_array) & (time_to_maturity > float(min_time_to_maturity))
    active_mask = live_mask & (exposure_norm_array > float(exposure_norm_floor))
    if mtm_abs is not None:
        active_mask = active_mask | (live_mask & (np.asarray(mtm_abs, dtype=np.float64) > float(mtm_floor)))
    return active_mask


def solve_scaled_ridge_least_squares(
    residual_pnl: np.ndarray,
    hedge_pnl_exposures: np.ndarray,
    ridge: float,
    *,
    rcond: float = 1.0e-12,
) -> tuple[np.ndarray, OverlaySolveDiagnostics]:
    """Solve a scaled ridge regression problem in minimum-norm form.

    Parameters
    ----------
    residual_pnl:
        Target residual exposure in PnL units, shape `(n_exposures,)`.
    hedge_pnl_exposures:
        Hedge exposure matrix in PnL units, shape `(n_instruments, n_exposures)`.
        The hedge portfolio exposure is `positions @ hedge_pnl_exposures`.
    ridge:
        Ridge parameter in the scaled space.

    Returns
    -------
    positions, diagnostics
        `positions` has shape `(n_instruments,)`.
    """

    residual = np.asarray(residual_pnl, dtype=np.float64)
    hedge = np.asarray(hedge_pnl_exposures, dtype=np.float64)
    if hedge.ndim != 2:
        raise ValueError("hedge_pnl_exposures must be two-dimensional.")
    if residual.ndim != 1:
        raise ValueError("residual_pnl must be one-dimensional.")
    if hedge.shape[1] != residual.shape[0]:
        raise ValueError("Residual dimension must match hedge exposure columns.")
    if hedge.shape[0] == 0 or hedge.shape[1] == 0:
        diagnostics = OverlaySolveDiagnostics(
            path_id=-1,
            time=float("nan"),
            active_instrument_ids=tuple(),
            pruned_instrument_ids=tuple(),
            active_instrument_count=0,
            effective_rank=0,
            ridge_used=float(max(ridge, 0.0)),
            condition_ratio=float("inf"),
            scaled_residual_norm=float(np.linalg.norm(residual)),
            post_fit_scaled_residual_norm=float(np.linalg.norm(residual)),
            solution_norm=0.0,
        )
        return np.zeros(hedge.shape[0], dtype=np.float64), diagnostics

    # Solve A x = b with A = hedge.T in a ridge-regularized SVD basis.
    a_matrix = hedge.T
    u, singular_values, vt = np.linalg.svd(a_matrix, full_matrices=False)
    if singular_values.size == 0:
        diagnostics = OverlaySolveDiagnostics(
            path_id=-1,
            time=float("nan"),
            active_instrument_ids=tuple(),
            pruned_instrument_ids=tuple(),
            active_instrument_count=0,
            effective_rank=0,
            ridge_used=float(max(ridge, 0.0)),
            condition_ratio=float("inf"),
            scaled_residual_norm=float(np.linalg.norm(residual)),
            post_fit_scaled_residual_norm=float(np.linalg.norm(residual)),
            solution_norm=0.0,
        )
        return np.zeros(hedge.shape[0], dtype=np.float64), diagnostics

    ridge_used = float(max(ridge, 0.0))
    cutoff = max(float(rcond) * float(singular_values[0]), 1.0e-18)
    effective_rank = int(np.sum(singular_values > cutoff))
    condition_ratio = float("inf") if singular_values[-1] <= 0.0 else float(singular_values[0] / singular_values[-1])

    projected = u.T @ residual
    if ridge_used > 0.0:
        damped = np.divide(
            singular_values,
            singular_values * singular_values + ridge_used,
            out=np.zeros_like(singular_values),
            where=(singular_values * singular_values + ridge_used) > 0.0,
        )
    else:
        damped = np.divide(
            1.0,
            singular_values,
            out=np.zeros_like(singular_values),
            where=singular_values > cutoff,
        )
    positions = vt.T @ (damped * projected)
    fitted_residual = a_matrix @ positions
    diagnostics = OverlaySolveDiagnostics(
        path_id=-1,
        time=float("nan"),
        active_instrument_ids=tuple(),
        pruned_instrument_ids=tuple(),
        active_instrument_count=hedge.shape[0],
        effective_rank=effective_rank,
        ridge_used=ridge_used,
        condition_ratio=condition_ratio,
        scaled_residual_norm=float(np.linalg.norm(residual)),
        post_fit_scaled_residual_norm=float(np.linalg.norm(fitted_residual - residual)),
        solution_norm=float(np.linalg.norm(positions)),
    )
    return positions, diagnostics
