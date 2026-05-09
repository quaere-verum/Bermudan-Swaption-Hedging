from __future__ import annotations

import numpy as np

from rates_hedging.core.arrays import ensure_1d, ensure_ndim_at_least
from rates_hedging.core.interpolation import linear_interp_batch


def interpolate_zero_rates_batch(
    zero_rates: np.ndarray,
    curve_node_times: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    """
    Interpolate zero rates in batch.

    Parameters
    ----------
    zero_rates:
        Array of shape `(..., n_curve_nodes)`.
    curve_node_times:
        Array of shape (n_curve_nodes,) containing tenor times.
    target_times:
        Array of shape (n_target_times,) containing target tenors.

    Returns
    -------
    np.ndarray
        Array of shape `(..., n_target_times)`.
    """

    return linear_interp_batch(zero_rates, curve_node_times, target_times)


def discount_factors_batch(
    zero_rates: np.ndarray,
    curve_node_times: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    """
    Compute discount factors from continuously compounded zero rates.

    Parameters
    ----------
    zero_rates:
        Array of shape `(..., n_curve_nodes)`.
    curve_node_times:
        Array of shape (n_curve_nodes,).
    target_times:
        Array of shape (n_target_times,) of year-fraction tenors.

    Returns
    -------
    np.ndarray
        Array of shape `(..., n_target_times)`.

    Formula
    -------
    P(t, T) = exp(-z(t, T) * (T - t)).
    """

    zero_rates_nd = ensure_ndim_at_least(np.asarray(zero_rates, dtype=np.float64), name="zero_rates", ndim=1)
    target_times_1d = ensure_1d(target_times, name="target_times")

    interpolated = interpolate_zero_rates_batch(
        zero_rates_nd,
        curve_node_times,
        np.maximum(target_times_1d, 0.0),
    )
    time_shape = (1,) * (interpolated.ndim - 1) + (target_times_1d.shape[0],)
    safe_target_times = np.maximum(target_times_1d, 0.0).reshape(time_shape)
    discount = np.exp(-interpolated * safe_target_times)
    if target_times_1d.size:
        discount[..., target_times_1d <= 0.0] = 1.0
    return discount


def forward_rates_from_discount_factors(
    df_start: np.ndarray,
    df_end: np.ndarray,
    accrual: float | np.ndarray,
) -> np.ndarray:
    """
    Compute simple forward rates from discount factors.

    Parameters
    ----------
    df_start:
        Array broadcast-compatible with the target batch shape.
    df_end:
        Array broadcast-compatible with the target batch shape.
    accrual:
        Scalar or array broadcast-compatible with df inputs.

    Returns
    -------
    np.ndarray
        Array broadcast from the inputs.

    Formula
    -------
    F = (P(t, T1) / P(t, T2) - 1) / accrual.
    """

    accrual_array = np.asarray(accrual, dtype=np.float64)
    safe_accrual = np.where(np.abs(accrual_array) > 1.0e-14, accrual_array, np.nan)
    forwards = (np.asarray(df_start) / np.asarray(df_end) - 1.0) / safe_accrual
    return np.nan_to_num(forwards, nan=0.0, posinf=0.0, neginf=0.0)


def swap_annuity_batch(
    discount_factors: np.ndarray,
    accruals: np.ndarray,
) -> np.ndarray:
    """
    Compute swap annuities in batch.

    Parameters
    ----------
    discount_factors:
        Array of shape `(..., n_payments)`.
    accruals:
        Array of shape (n_payments,).

    Returns
    -------
    np.ndarray
        Array of shape `(...)`.

    Convention
    ----------
    Annuity = sum_i accrual_i * P(t, T_i).
    """

    discount_nd = ensure_ndim_at_least(np.asarray(discount_factors, dtype=np.float64), name="discount_factors", ndim=1)
    accruals_1d = ensure_1d(accruals, name="accruals")
    if discount_nd.shape[-1] != accruals_1d.shape[0]:
        raise ValueError("discount_factors and accruals must align along payments.")
    return np.tensordot(discount_nd, accruals_1d, axes=([-1], [0]))


def par_swap_rate_batch(
    df_start: np.ndarray,
    df_end: np.ndarray,
    annuity: np.ndarray,
) -> np.ndarray:
    """
    Compute par swap rates in batch.

    Parameters
    ----------
    df_start:
        Array broadcast-compatible with the target batch shape.
    df_end:
        Array broadcast-compatible with the target batch shape.
    annuity:
        Array broadcast-compatible with the target batch shape.

    Returns
    -------
    np.ndarray
        Array broadcast from the inputs.

    Formula
    -------
    S = (P(t, T_start) - P(t, T_end)) / annuity.
    """

    numerator = np.asarray(df_start, dtype=np.float64) - np.asarray(df_end, dtype=np.float64)
    safe_annuity = np.where(np.abs(annuity) > 1.0e-14, annuity, np.nan)
    rates = numerator / safe_annuity
    return np.nan_to_num(rates, nan=0.0, posinf=0.0, neginf=0.0)
