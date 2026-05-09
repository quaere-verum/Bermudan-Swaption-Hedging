from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_QUANTILES = (0.01, 0.05, 0.5, 0.95, 0.99)


@dataclass(frozen=True)
class ResidualDiagnosticsConfig:
    """Configuration for residual-risk diagnostics."""

    ridge_alpha: float = 1.0e-8
    test_size: float = 0.3
    random_seed: int = 12345
    boundary_eta: tuple[float, ...] = (0.0, 10_000.0, 50_000.0, 100_000.0)
    n_pca_components: int = 3
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    var_level: float = 0.95


@dataclass(frozen=True)
class ResidualDiagnosticsInput:
    """
    Array-backed inputs for residual diagnostics.

    Shape conventions
    -----------------
    times:
        Optional array of shape ``(T,)``.
    reference_values:
        Optional array of shape ``(N, T)`` containing ``V_ref_t``.
    semistatic_portfolio_values:
        Optional array of shape ``(N, T)`` containing semi-static hedge MTM.
    semistatic_cash_values:
        Optional array of shape ``(N, T)``. When supplied, it is added to
        ``semistatic_portfolio_values`` before computing ``R_t``.
    hedging_errors:
        Optional array of shape ``(N,)`` or ``(N, T)``. For short-target runs,
        terminal residual is ``-hedging_error``.
    exercise_values / continuation_values:
        Optional arrays of shape ``(N, M)`` on ``monitor_times``.
    market arrays:
        Optional arrays of shape ``(N, T, d)``.
    """

    times: np.ndarray | None = None
    reference_values: np.ndarray | None = None
    semistatic_portfolio_values: np.ndarray | None = None
    semistatic_cash_values: np.ndarray | None = None
    hedging_errors: np.ndarray | None = None
    exercise_values: np.ndarray | None = None
    continuation_values: np.ndarray | None = None
    exercise_decisions: np.ndarray | None = None
    exercise_times: np.ndarray | None = None
    monitor_times: np.ndarray | None = None
    swap_rates: np.ndarray | None = None
    curve_points: np.ndarray | None = None
    swaption_prices: np.ndarray | None = None
    swaption_vols: np.ndarray | None = None
    hedge_instrument_values: np.ndarray | None = None
    hedge_instrument_groups: Mapping[str, np.ndarray | list[int]] | None = None
    training_state_values: np.ndarray | None = None
    training_state_mean: np.ndarray | None = None
    training_state_cov: np.ndarray | None = None
    path_ids: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def summary_stats(
    values: np.ndarray,
    *,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
    var_level: float = 0.95,
) -> dict[str, float]:
    """
    Compute pathwise error summary statistics.

    Parameters
    ----------
    values:
        Array with arbitrary shape. Non-finite values are ignored.

    Returns
    -------
    dict[str, float]
        Count, RMSE, MAE, bias, standard deviation, quantiles, VaR and CVaR
        of the upper tail of ``values``.
    """

    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"count": 0}
    stats: dict[str, float] = {
        "count": int(arr.size),
        "bias": float(np.mean(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "rmse": float(np.sqrt(np.mean(arr * arr))),
        "mae": float(np.mean(np.abs(arr))),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
    for q in quantiles:
        stats[f"q{int(round(100 * q)):02d}"] = float(np.quantile(arr, q))
    var = float(np.quantile(arr, var_level))
    tail = arr[arr >= var]
    stats[f"var_{int(round(100 * var_level))}"] = var
    stats[f"cvar_{int(round(100 * var_level))}"] = float(np.mean(tail)) if tail.size else var
    return stats


def compute_residual_path(
    reference_values: np.ndarray,
    semistatic_portfolio_values: np.ndarray,
    semistatic_cash_values: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute ``R_t = V_ref_t - Pi_SS_t`` in batch.

    Parameters
    ----------
    reference_values:
        Array of shape ``(N, T)``.
    semistatic_portfolio_values:
        Array of shape ``(N, T)``.
    semistatic_cash_values:
        Optional array of shape ``(N, T)`` added to the portfolio value.

    Returns
    -------
    np.ndarray
        Residual path with shape ``(N, T)``.
    """

    reference = _ensure_2d(reference_values, "reference_values")
    portfolio = _ensure_2d(semistatic_portfolio_values, "semistatic_portfolio_values")
    if reference.shape != portfolio.shape:
        raise ValueError(f"reference_values shape {reference.shape} does not match portfolio shape {portfolio.shape}.")
    total_portfolio = portfolio
    if semistatic_cash_values is not None:
        cash = _ensure_2d(semistatic_cash_values, "semistatic_cash_values")
        if cash.shape != portfolio.shape:
            raise ValueError(f"semistatic_cash_values shape {cash.shape} does not match portfolio shape {portfolio.shape}.")
        total_portfolio = total_portfolio + cash
    return reference - total_portfolio


def compute_residual_increments(residual_path: np.ndarray) -> np.ndarray:
    """
    Compute residual increments ``dR_k = R_{t_{k+1}} - R_{t_k}``.

    Parameters
    ----------
    residual_path:
        Array of shape ``(N, T)``.

    Returns
    -------
    np.ndarray
        Array of shape ``(N, T - 1)``.
    """

    residual = _ensure_2d(residual_path, "residual_path")
    if residual.shape[1] < 2:
        return np.empty((residual.shape[0], 0), dtype=np.float64)
    return np.diff(residual, axis=1)


def residual_by_date_frame(
    *,
    residual_path: np.ndarray | None,
    times: np.ndarray | None,
    terminal_residual: np.ndarray | None,
    config: ResidualDiagnosticsConfig,
) -> pd.DataFrame:
    """Build date-level residual and residual-increment diagnostics."""

    rows: list[dict[str, Any]] = []
    if residual_path is not None:
        residual = _ensure_2d(residual_path, "residual_path")
        date_times = _times_or_index(times, residual.shape[1])
        increments = compute_residual_increments(residual)
        for idx in range(residual.shape[1]):
            rows.append(
                {
                    "diagnostic": "residual_level",
                    "time_idx": idx,
                    "time": float(date_times[idx]),
                    **summary_stats(residual[:, idx], quantiles=config.quantiles, var_level=config.var_level),
                }
            )
        for idx in range(increments.shape[1]):
            rows.append(
                {
                    "diagnostic": "residual_increment",
                    "time_idx": idx,
                    "time": float(date_times[idx]),
                    "next_time": float(date_times[idx + 1]),
                    **summary_stats(increments[:, idx], quantiles=config.quantiles, var_level=config.var_level),
                }
            )
    if terminal_residual is not None:
        rows.append(
            {
                "diagnostic": "terminal_residual",
                "time_idx": -1,
                "time": np.nan if times is None or len(times) == 0 else float(np.asarray(times)[-1]),
                **summary_stats(terminal_residual, quantiles=config.quantiles, var_level=config.var_level),
            }
        )
    return pd.DataFrame(rows)


def boundary_diagnostics_frame(
    *,
    exercise_values: np.ndarray,
    continuation_values: np.ndarray,
    monitor_times: np.ndarray | None,
    terminal_residual: np.ndarray | None,
    residual_path: np.ndarray | None,
    exercise_decisions: np.ndarray | None,
    residual_times: np.ndarray | None = None,
    oracle_exercise_decisions: np.ndarray | None = None,
    config: ResidualDiagnosticsConfig,
) -> pd.DataFrame:
    """
    Compute exercise-boundary conditional residual diagnostics.

    Boundary distance is ``C_t - h_t``. Positive values are continuation region,
    negative values are exercise region.
    """

    h = _ensure_2d(exercise_values, "exercise_values")
    c = _ensure_2d(continuation_values, "continuation_values")
    if h.shape != c.shape:
        raise ValueError(f"exercise_values shape {h.shape} does not match continuation_values shape {c.shape}.")
    distance = c - h
    times = _times_or_index(monitor_times, h.shape[1])
    residual_for_monitor = _monitor_residual_values(
        residual_path=residual_path,
        terminal_residual=terminal_residual,
        n_paths=h.shape[0],
        n_monitors=h.shape[1],
        residual_times=residual_times,
        monitor_times=times,
    )

    rows: list[dict[str, Any]] = []
    regions = {
        "exercise": distance < 0.0,
        "continuation": distance > 0.0,
    }
    for eta in config.boundary_eta:
        regions[f"near_boundary_eta_{eta:g}"] = np.abs(distance) <= float(eta)

    for monitor_idx in range(h.shape[1]):
        values = residual_for_monitor[:, monitor_idx]
        for region_name, mask_2d in regions.items():
            mask = mask_2d[:, monitor_idx]
            rows.append(
                {
                    "monitor_idx": monitor_idx,
                    "time": float(times[monitor_idx]),
                    "region": region_name,
                    "eta": _eta_from_region(region_name),
                    "boundary_distance_mean": float(np.nanmean(distance[mask, monitor_idx])) if np.any(mask) else np.nan,
                    **summary_stats(values[mask], quantiles=config.quantiles, var_level=config.var_level),
                }
            )
        rows.append(
            {
                "monitor_idx": monitor_idx,
                "time": float(times[monitor_idx]),
                "region": "all",
                "eta": np.nan,
                "boundary_distance_mean": float(np.nanmean(distance[:, monitor_idx])),
                **summary_stats(values, quantiles=config.quantiles, var_level=config.var_level),
            }
        )

    if exercise_decisions is not None and oracle_exercise_decisions is not None:
        decisions = np.asarray(exercise_decisions, dtype=bool)
        oracle = np.asarray(oracle_exercise_decisions, dtype=bool)
        if decisions.shape == oracle.shape == h.shape:
            disagreement = decisions != oracle
            for monitor_idx in range(h.shape[1]):
                rows.append(
                    {
                        "monitor_idx": monitor_idx,
                        "time": float(times[monitor_idx]),
                        "region": "policy_disagreement",
                        "eta": np.nan,
                        "disagreement_rate": float(np.mean(disagreement[:, monitor_idx])),
                        **summary_stats(
                            residual_for_monitor[:, monitor_idx][disagreement[:, monitor_idx]],
                            quantiles=config.quantiles,
                            var_level=config.var_level,
                        ),
                    }
                )
    return pd.DataFrame(rows)


def linear_hedgeability_by_date_frame(
    *,
    residual_path: np.ndarray,
    hedge_instrument_values: np.ndarray,
    times: np.ndarray | None,
    instrument_groups: Mapping[str, np.ndarray | list[int]] | None,
    config: ResidualDiagnosticsConfig,
) -> pd.DataFrame:
    """
    Estimate out-of-sample linear hedgeability of ``dR`` by ``dH``.

    The train/test split is by path and is reused across dates to avoid
    leakage across time rows.
    """

    residual = _ensure_2d(residual_path, "residual_path")
    hedge_values = _ensure_3d(hedge_instrument_values, "hedge_instrument_values")
    if hedge_values.shape[:2] != residual.shape:
        raise ValueError(
            "hedge_instrument_values leading shape "
            f"{hedge_values.shape[:2]} does not match residual_path shape {residual.shape}."
        )
    d_r = compute_residual_increments(residual)
    d_h = np.diff(hedge_values, axis=1)
    n_paths, n_intervals, n_instr = d_h.shape
    train_idx, test_idx = _path_train_test_split(n_paths, config.test_size, config.random_seed)
    groups = _normalize_groups(instrument_groups, n_instr)
    date_times = _times_or_index(times, residual.shape[1])

    rows: list[dict[str, Any]] = []
    for interval_idx in range(n_intervals):
        y_train_all = d_r[train_idx, interval_idx]
        y_test_all = d_r[test_idx, interval_idx]
        for group_name, indices in groups.items():
            x_train = d_h[train_idx, interval_idx, :][:, indices]
            x_test = d_h[test_idx, interval_idx, :][:, indices]
            fit = _fit_and_score_linear_hedge(
                x_train=x_train,
                y_train=y_train_all,
                x_test=x_test,
                y_test=y_test_all,
                ridge_alpha=config.ridge_alpha,
            )
            rows.append(
                {
                    "instrument_set": group_name,
                    "time_idx": interval_idx,
                    "time": float(date_times[interval_idx]),
                    "next_time": float(date_times[interval_idx + 1]),
                    "n_train": int(train_idx.size),
                    "n_test": int(test_idx.size),
                    **fit,
                }
            )
    return pd.DataFrame(rows)


def pca_diagnostics_frame(
    *,
    residual_path: np.ndarray,
    curve_values: np.ndarray,
    times: np.ndarray | None,
    config: ResidualDiagnosticsConfig,
) -> pd.DataFrame:
    """
    Regress residual increments on PCA factors of curve increments.

    PCA loadings are estimated on the train split only for each date.
    """

    residual = _ensure_2d(residual_path, "residual_path")
    curve = _ensure_3d(curve_values, "curve_values")
    if curve.shape[:2] != residual.shape:
        raise ValueError(f"curve_values shape {curve.shape[:2]} does not match residual shape {residual.shape}.")
    d_r = compute_residual_increments(residual)
    d_x = np.diff(curve, axis=1)
    n_paths, n_intervals, n_features = d_x.shape
    n_components = max(1, min(int(config.n_pca_components), n_features))
    train_idx, test_idx = _path_train_test_split(n_paths, config.test_size, config.random_seed)
    date_times = _times_or_index(times, residual.shape[1])

    rows: list[dict[str, Any]] = []
    for interval_idx in range(n_intervals):
        x_train_raw = d_x[train_idx, interval_idx, :]
        x_test_raw = d_x[test_idx, interval_idx, :]
        mean = np.mean(x_train_raw, axis=0)
        x_train = x_train_raw - mean[None, :]
        x_test = x_test_raw - mean[None, :]
        _, singular_values, vt = np.linalg.svd(x_train, full_matrices=False)
        components = vt[:n_components, :]
        train_scores = x_train @ components.T
        test_scores = x_test @ components.T
        fit = _fit_and_score_linear_hedge(
            x_train=train_scores,
            y_train=d_r[train_idx, interval_idx],
            x_test=test_scores,
            y_test=d_r[test_idx, interval_idx],
            ridge_alpha=config.ridge_alpha,
        )
        total_var = float(np.sum(singular_values * singular_values))
        explained = (singular_values[:n_components] ** 2) / total_var if total_var > 0 else np.zeros(n_components)
        rows.append(
            {
                "diagnostic": "pca_fit",
                "time_idx": interval_idx,
                "time": float(date_times[interval_idx]),
                "next_time": float(date_times[interval_idx + 1]),
                "n_components": n_components,
                "explained_variance_ratio_sum": float(np.sum(explained)),
                "explained_variance_ratios": json.dumps([float(x) for x in explained]),
                "loadings": json.dumps(components.tolist()),
                **fit,
            }
        )
        factor_names = ("level", "slope", "curvature")
        for factor_idx in range(min(n_components, 3)):
            scores = test_scores[:, factor_idx]
            for bucket_name, mask in _quantile_bucket_masks(scores).items():
                rows.append(
                    {
                        "diagnostic": "pca_factor_bucket",
                        "time_idx": interval_idx,
                        "time": float(date_times[interval_idx]),
                        "next_time": float(date_times[interval_idx + 1]),
                        "factor": factor_names[factor_idx],
                        "bucket": bucket_name,
                        **summary_stats(d_r[test_idx, interval_idx][mask], quantiles=config.quantiles, var_level=config.var_level),
                    }
                )
    return pd.DataFrame(rows)


def market_state_bucket_frame(
    *,
    residual_path: np.ndarray,
    market_values: np.ndarray,
    times: np.ndarray | None,
    config: ResidualDiagnosticsConfig,
    market_name: str,
) -> pd.DataFrame:
    """Bucket residual increments by level/slope/curvature market moves."""

    residual = _ensure_2d(residual_path, "residual_path")
    market = _ensure_3d(market_values, "market_values")
    if market.shape[:2] != residual.shape:
        raise ValueError(f"market_values shape {market.shape[:2]} does not match residual shape {residual.shape}.")
    d_r = compute_residual_increments(residual)
    d_x = np.diff(market, axis=1)
    features = _level_slope_curvature(d_x)
    date_times = _times_or_index(times, residual.shape[1])
    rows: list[dict[str, Any]] = []
    for interval_idx in range(d_r.shape[1]):
        for feature_name, feature_values in features.items():
            values = feature_values[:, interval_idx]
            for bucket_name, mask in _quantile_bucket_masks(values).items():
                rows.append(
                    {
                        "market_name": market_name,
                        "feature": feature_name,
                        "bucket": bucket_name,
                        "time_idx": interval_idx,
                        "time": float(date_times[interval_idx]),
                        "next_time": float(date_times[interval_idx + 1]),
                        **summary_stats(d_r[:, interval_idx][mask], quantiles=config.quantiles, var_level=config.var_level),
                    }
                )
    return pd.DataFrame(rows)


def training_domain_diagnostics_frame(
    *,
    residual_path: np.ndarray | None,
    terminal_residual: np.ndarray | None,
    state_values: np.ndarray,
    mean: np.ndarray,
    covariance: np.ndarray,
    times: np.ndarray | None,
    config: ResidualDiagnosticsConfig,
) -> pd.DataFrame:
    """Compute residual diagnostics by Mahalanobis distance to training domain."""

    x = np.asarray(state_values, dtype=np.float64)
    if x.ndim == 2:
        x = x[:, None, :]
    if x.ndim != 3:
        raise ValueError("training_state_values must have shape (N, D) or (N, T, D).")
    mu = np.asarray(mean, dtype=np.float64).reshape(-1)
    cov = np.asarray(covariance, dtype=np.float64)
    if cov.shape != (mu.size, mu.size):
        raise ValueError(f"training_state_cov shape {cov.shape} is incompatible with mean length {mu.size}.")
    inv_cov = np.linalg.pinv(cov, hermitian=True, rcond=1.0e-10)
    centered = x - mu.reshape(1, 1, -1)
    distances = np.sqrt(np.maximum(np.einsum("ntd,dd,ntd->nt", centered, inv_cov, centered), 0.0))
    if residual_path is not None:
        residual_values = _ensure_2d(residual_path, "residual_path")
        if residual_values.shape != distances.shape:
            if residual_values.shape[1] == 1 and distances.shape[1] > 1:
                residual_values = np.broadcast_to(residual_values, distances.shape)
            else:
                raise ValueError("training_state_values and residual_path have incompatible time dimensions.")
    elif terminal_residual is not None:
        residual_values = np.broadcast_to(np.asarray(terminal_residual, dtype=np.float64).reshape(-1, 1), distances.shape)
    else:
        raise ValueError("training-domain diagnostics require residual_path or terminal_residual.")

    date_times = _times_or_index(times, distances.shape[1])
    rows: list[dict[str, Any]] = []
    bucket_edges = (0.0, 0.5, 0.9, 0.95, 0.99, 1.0)
    for time_idx in range(distances.shape[1]):
        d = distances[:, time_idx]
        finite = np.isfinite(d)
        if not np.any(finite):
            continue
        quantile_values = np.quantile(d[finite], bucket_edges)
        for lo_idx, hi_idx in zip(range(len(bucket_edges) - 1), range(1, len(bucket_edges))):
            lo_q = bucket_edges[lo_idx]
            hi_q = bucket_edges[hi_idx]
            lo = quantile_values[lo_idx]
            hi = quantile_values[hi_idx]
            if hi_q == 1.0:
                mask = finite & (d >= lo) & (d <= hi)
            else:
                mask = finite & (d >= lo) & (d < hi)
            rows.append(
                {
                    "time_idx": time_idx,
                    "time": float(date_times[time_idx]),
                    "distance_bucket": f"{int(100 * lo_q)}-{int(100 * hi_q)}%",
                    "distance_min": float(lo),
                    "distance_max": float(hi),
                    "distance_mean": float(np.mean(d[mask])) if np.any(mask) else np.nan,
                    **summary_stats(residual_values[:, time_idx][mask], quantiles=config.quantiles, var_level=config.var_level),
                }
            )
    return pd.DataFrame(rows)


def run_residual_diagnostics(
    inputs: ResidualDiagnosticsInput,
    config: ResidualDiagnosticsConfig,
) -> dict[str, Any]:
    """Run all residual diagnostics that are supported by available inputs."""

    missing: list[str] = []
    residual_path = None
    residual_increments = None
    terminal_residual = None
    terminal_hedging_error = None

    if inputs.reference_values is not None and inputs.semistatic_portfolio_values is not None:
        residual_path = compute_residual_path(
            inputs.reference_values,
            inputs.semistatic_portfolio_values,
            inputs.semistatic_cash_values,
        )
        residual_increments = compute_residual_increments(residual_path)
        terminal_residual = residual_path[:, -1]
    else:
        missing.append("reference_values or semistatic_portfolio_values")

    if inputs.hedging_errors is not None:
        hedging_errors = np.asarray(inputs.hedging_errors, dtype=np.float64)
        if hedging_errors.ndim == 2:
            terminal_hedging_error = hedging_errors[:, -1]
        else:
            terminal_hedging_error = hedging_errors.reshape(-1)
        if terminal_residual is None:
            # Short-target accounting: positive hedging error is seller profit,
            # while positive residual means liability exceeds hedge value.
            terminal_residual = -terminal_hedging_error
    else:
        missing.append("hedging_errors")

    residual_by_date = residual_by_date_frame(
        residual_path=residual_path,
        times=inputs.times,
        terminal_residual=terminal_residual,
        config=config,
    )

    boundary = None
    if inputs.exercise_values is not None and inputs.continuation_values is not None:
        boundary = boundary_diagnostics_frame(
            exercise_values=inputs.exercise_values,
            continuation_values=inputs.continuation_values,
            monitor_times=inputs.monitor_times,
            residual_times=inputs.times,
            terminal_residual=terminal_residual,
            residual_path=residual_path,
            exercise_decisions=inputs.exercise_decisions,
            config=config,
        )
    else:
        missing.append("exercise_values or continuation_values")

    hedgeability_frames: list[pd.DataFrame] = []
    if residual_path is not None and inputs.hedge_instrument_values is not None:
        hedgeability_frames.append(
            linear_hedgeability_by_date_frame(
                residual_path=residual_path,
                hedge_instrument_values=inputs.hedge_instrument_values,
                times=inputs.times,
                instrument_groups=inputs.hedge_instrument_groups,
                config=config,
            )
        )
    else:
        missing.append("residual_path or hedge_instrument_values")

    if residual_path is not None and inputs.swaption_prices is not None:
        n_vars = _ensure_3d(inputs.swaption_prices, "swaption_prices").shape[-1]
        hedgeability_frames.append(
            linear_hedgeability_by_date_frame(
                residual_path=residual_path,
                hedge_instrument_values=inputs.swaption_prices,
                times=inputs.times,
                instrument_groups={"swaption_price_variables": np.arange(n_vars)},
                config=config,
            )
        )
    else:
        missing.append("residual_path or swaption_prices")

    if residual_path is not None and inputs.swaption_vols is not None:
        n_vars = _ensure_3d(inputs.swaption_vols, "swaption_vols").shape[-1]
        hedgeability_frames.append(
            linear_hedgeability_by_date_frame(
                residual_path=residual_path,
                hedge_instrument_values=inputs.swaption_vols,
                times=inputs.times,
                instrument_groups={"swaption_vol_variables": np.arange(n_vars)},
                config=config,
            )
        )
    else:
        missing.append("residual_path or swaption_vols")
    hedgeability = pd.concat(hedgeability_frames, ignore_index=True) if hedgeability_frames else None

    pca = None
    if residual_path is not None and (inputs.curve_points is not None or inputs.swap_rates is not None):
        curve_values = inputs.curve_points if inputs.curve_points is not None else inputs.swap_rates
        pca = pca_diagnostics_frame(
            residual_path=residual_path,
            curve_values=curve_values,
            times=inputs.times,
            config=config,
        )
    else:
        missing.append("residual_path and curve_points/swap_rates")

    market_bucket = None
    if residual_path is not None:
        frames = []
        if inputs.curve_points is not None:
            frames.append(
                market_state_bucket_frame(
                    residual_path=residual_path,
                    market_values=inputs.curve_points,
                    times=inputs.times,
                    config=config,
                    market_name="curve_points",
                )
            )
        if inputs.swap_rates is not None:
            frames.append(
                market_state_bucket_frame(
                    residual_path=residual_path,
                    market_values=inputs.swap_rates,
                    times=inputs.times,
                    config=config,
                    market_name="swap_rates",
                )
            )
        market_bucket = pd.concat(frames, ignore_index=True) if frames else None
    if market_bucket is None:
        missing.append("residual_path and market-state arrays")

    training_domain = None
    if (
        inputs.training_state_values is not None
        and inputs.training_state_mean is not None
        and inputs.training_state_cov is not None
    ):
        training_domain = training_domain_diagnostics_frame(
            residual_path=residual_path,
            terminal_residual=terminal_residual,
            state_values=inputs.training_state_values,
            mean=inputs.training_state_mean,
            covariance=inputs.training_state_cov,
            times=inputs.times,
            config=config,
        )
    else:
        missing.append("training_state_values/mean/cov")

    terminal_summary = {}
    if terminal_residual is not None:
        terminal_summary["terminal_residual"] = summary_stats(
            terminal_residual,
            quantiles=config.quantiles,
            var_level=config.var_level,
        )
    if terminal_hedging_error is not None:
        terminal_summary["terminal_semistatic_hedging_error"] = summary_stats(
            terminal_hedging_error,
            quantiles=config.quantiles,
            var_level=config.var_level,
        )

    report = {
        "residual_path": residual_path,
        "residual_increments": residual_increments,
        "terminal_residual": terminal_residual,
        "terminal_hedging_error": terminal_hedging_error,
        "residual_by_date": residual_by_date,
        "hedgeability_by_date": hedgeability,
        "boundary_diagnostics": boundary,
        "pca_diagnostics": pca,
        "market_state_bucket_diagnostics": market_bucket,
        "training_domain_diagnostics": training_domain,
        "summary": {
            "terminal": terminal_summary,
            "missing_inputs": sorted(set(missing)),
            "config": {
                "ridge_alpha": config.ridge_alpha,
                "test_size": config.test_size,
                "random_seed": config.random_seed,
                "boundary_eta": list(config.boundary_eta),
                "n_pca_components": config.n_pca_components,
            },
            "input_metadata": dict(inputs.metadata),
        },
    }
    return report


def write_residual_diagnostics_report(
    report: Mapping[str, Any],
    output_dir: Path,
    *,
    times: np.ndarray | None = None,
    boundary_eta: tuple[float, ...] = (),
) -> None:
    """Write residual diagnostics JSON, CSV files, and simple matplotlib plots."""

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    summary = dict(report["summary"])
    with (output_dir / "residual_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(_json_safe(summary), handle, indent=2, sort_keys=True)

    _write_frame(report.get("residual_by_date"), output_dir / "residual_by_date.csv")
    _write_frame(report.get("hedgeability_by_date"), output_dir / "hedgeability_by_date.csv")
    _write_frame(report.get("boundary_diagnostics"), output_dir / "boundary_diagnostics.csv")
    _write_frame(report.get("pca_diagnostics"), output_dir / "pca_diagnostics.csv")
    _write_frame(report.get("training_domain_diagnostics"), output_dir / "training_domain_diagnostics.csv")
    _write_frame(report.get("market_state_bucket_diagnostics"), output_dir / "market_state_bucket_diagnostics.csv")

    _plot_terminal_histogram(report.get("terminal_residual"), plot_dir / "terminal_residual_histogram.png")
    _plot_residual_rmse_by_date(report.get("residual_by_date"), plot_dir / "residual_rmse_by_date.png")
    _plot_variance_reduction(report.get("hedgeability_by_date"), plot_dir / "variance_reduction_by_date.png")
    _plot_boundary(report.get("boundary_diagnostics"), plot_dir / "residual_vs_boundary_distance.png")
    _plot_training_domain(
        report.get("training_domain_diagnostics"),
        plot_dir / "residual_vs_training_domain_distance.png",
    )
    _plot_pca(report.get("pca_diagnostics"), plot_dir / "residual_explained_by_curve_pca.png")


def _fit_and_score_linear_hedge(
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    ridge_alpha: float,
) -> dict[str, Any]:
    train_mask = np.isfinite(y_train) & np.all(np.isfinite(x_train), axis=1)
    test_mask = np.isfinite(y_test) & np.all(np.isfinite(x_test), axis=1)
    x_train = x_train[train_mask]
    y_train = y_train[train_mask]
    x_test = x_test[test_mask]
    y_test = y_test[test_mask]
    if x_train.shape[0] == 0 or x_test.shape[0] == 0 or x_train.shape[1] == 0:
        beta = np.zeros(x_train.shape[1] if x_train.ndim == 2 else 0)
        return _empty_fit_result(beta, y_test)
    u, singular_values, vt = np.linalg.svd(x_train, full_matrices=False)
    alpha = max(float(ridge_alpha), 0.0)
    if singular_values.size == 0:
        beta = np.zeros(x_train.shape[1], dtype=np.float64)
    else:
        # SVD ridge is rank-revealing and remains stable when hedge columns
        # are collinear or temporarily dead, which is common around expiry.
        shrink = singular_values / (singular_values * singular_values + alpha)
        beta = vt.T @ (shrink * (u.T @ y_train))
    residual_after = y_test - x_test @ beta
    var_before = float(np.var(y_test, ddof=1)) if y_test.size > 1 else 0.0
    var_after = float(np.var(residual_after, ddof=1)) if residual_after.size > 1 else 0.0
    condition = float(singular_values[0] / singular_values[-1]) if singular_values.size and singular_values[-1] > 0 else np.inf
    effective_rank = int(np.count_nonzero(singular_values > max(singular_values[0] if singular_values.size else 0.0, 1.0) * 1.0e-10))
    return {
        "variance_reduction": float(1.0 - var_after / var_before) if var_before > 0 else np.nan,
        "rmse_before": float(np.sqrt(np.mean(y_test * y_test))) if y_test.size else np.nan,
        "rmse_after": float(np.sqrt(np.mean(residual_after * residual_after))) if residual_after.size else np.nan,
        "beta": json.dumps([float(x) for x in beta]),
        "condition_number": condition,
        "effective_rank": effective_rank,
    }


def _empty_fit_result(beta: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
    return {
        "variance_reduction": np.nan,
        "rmse_before": float(np.sqrt(np.mean(y_test * y_test))) if y_test.size else np.nan,
        "rmse_after": float(np.sqrt(np.mean(y_test * y_test))) if y_test.size else np.nan,
        "beta": json.dumps([float(x) for x in beta]),
        "condition_number": np.nan,
        "effective_rank": 0,
    }


def _path_train_test_split(n_paths: int, test_size: float, random_seed: int) -> tuple[np.ndarray, np.ndarray]:
    if n_paths < 2:
        raise ValueError("At least two paths are required for train/test diagnostics.")
    rng = np.random.default_rng(random_seed)
    indices = np.arange(n_paths)
    rng.shuffle(indices)
    n_test = int(round(float(test_size) * n_paths))
    n_test = min(max(n_test, 1), n_paths - 1)
    return np.sort(indices[n_test:]), np.sort(indices[:n_test])


def _normalize_groups(
    groups: Mapping[str, np.ndarray | list[int]] | None,
    n_instruments: int,
) -> dict[str, np.ndarray]:
    if groups is None:
        return {"combined": np.arange(n_instruments, dtype=np.int64)}
    normalized: dict[str, np.ndarray] = {}
    for name, indices in groups.items():
        arr = np.asarray(indices, dtype=np.int64)
        arr = arr[(arr >= 0) & (arr < n_instruments)]
        if arr.size:
            normalized[str(name)] = arr
    if "combined" not in normalized:
        all_indices = np.unique(np.concatenate(list(normalized.values()))) if normalized else np.arange(n_instruments)
        if all_indices.size:
            normalized["combined"] = all_indices
    return normalized


def _level_slope_curvature(increments: np.ndarray) -> dict[str, np.ndarray]:
    level = np.mean(increments, axis=-1)
    if increments.shape[-1] == 1:
        slope = increments[..., 0]
        curvature = np.zeros_like(slope)
    else:
        slope = increments[..., -1] - increments[..., 0]
        mid = increments[..., increments.shape[-1] // 2]
        curvature = mid - 0.5 * (increments[..., 0] + increments[..., -1])
    return {"level": level, "slope": slope, "curvature": curvature}


def _quantile_bucket_masks(values: np.ndarray) -> dict[str, np.ndarray]:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if np.count_nonzero(finite) == 0:
        return {"all": finite}
    q = np.quantile(arr[finite], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    buckets: dict[str, np.ndarray] = {}
    for idx in range(5):
        lo = q[idx]
        hi = q[idx + 1]
        if idx == 4:
            mask = finite & (arr >= lo) & (arr <= hi)
        else:
            mask = finite & (arr >= lo) & (arr < hi)
        buckets[f"q{idx + 1}"] = mask
    return buckets


def _monitor_residual_values(
    *,
    residual_path: np.ndarray | None,
    terminal_residual: np.ndarray | None,
    n_paths: int,
    n_monitors: int,
    residual_times: np.ndarray | None = None,
    monitor_times: np.ndarray | None = None,
) -> np.ndarray:
    if residual_path is not None:
        residual = _ensure_2d(residual_path, "residual_path")
        if residual.shape[1] == n_monitors:
            return residual
        if residual_times is not None and monitor_times is not None:
            residual_grid = np.asarray(residual_times, dtype=np.float64)
            monitor_grid = np.asarray(monitor_times, dtype=np.float64)
            indices = np.asarray(
                [int(np.argmin(np.abs(residual_grid - monitor_time))) for monitor_time in monitor_grid],
                dtype=np.int64,
            )
        else:
            indices = np.linspace(0, residual.shape[1] - 1, n_monitors).round().astype(int)
        return residual[:, indices]
    if terminal_residual is None:
        return np.full((n_paths, n_monitors), np.nan, dtype=np.float64)
    terminal = np.asarray(terminal_residual, dtype=np.float64).reshape(-1)
    return np.broadcast_to(terminal[:, None], (terminal.shape[0], n_monitors)).copy()


def _eta_from_region(region_name: str) -> float:
    marker = "near_boundary_eta_"
    if region_name.startswith(marker):
        return float(region_name[len(marker) :])
    return np.nan


def _times_or_index(times: np.ndarray | None, n_times: int) -> np.ndarray:
    if times is None:
        return np.arange(n_times, dtype=np.float64)
    arr = np.asarray(times, dtype=np.float64)
    if arr.shape[0] != n_times:
        return np.arange(n_times, dtype=np.float64)
    return arr


def _ensure_2d(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"{name} must have shape (N,) or (N, T), got {arr.shape}.")
    return arr


def _ensure_3d(values: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"{name} must have shape (N, T, d), got {arr.shape}.")
    return arr


def _write_frame(frame: Any, path: Path) -> None:
    if isinstance(frame, pd.DataFrame) and not frame.empty:
        frame.to_csv(path, index=False)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _plot_terminal_histogram(values: Any, path: Path) -> None:
    if values is None:
        return
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return
    plt.figure(figsize=(7, 4))
    plt.hist(arr, bins=50, color="#315f72", alpha=0.85)
    plt.title("Terminal Semi-Static Residual")
    plt.xlabel("Residual")
    plt.ylabel("Path count")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_residual_rmse_by_date(frame: Any, path: Path) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty or "rmse" not in frame.columns:
        return
    plt.figure(figsize=(7, 4))
    for diagnostic, group in frame.groupby("diagnostic"):
        if diagnostic not in {"residual_level", "residual_increment"}:
            continue
        plt.plot(group["time"], group["rmse"], marker="o", label=diagnostic)
    if not plt.gca().has_data():
        plt.close()
        return
    plt.title("Residual RMSE by Date")
    plt.xlabel("time")
    plt.ylabel("RMSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_variance_reduction(frame: Any, path: Path) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty or "variance_reduction" not in frame.columns:
        return
    plt.figure(figsize=(7, 4))
    for name, group in frame.groupby("instrument_set"):
        plt.plot(group["time"], group["variance_reduction"], marker="o", label=name)
    plt.axhline(0.0, color="black", linewidth=0.8)
    plt.title("Out-of-Sample Variance Reduction")
    plt.xlabel("time")
    plt.ylabel("variance reduction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_boundary(frame: Any, path: Path) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return
    subset = frame[frame["region"].astype(str).str.startswith("near_boundary_eta_")]
    if subset.empty or "rmse" not in subset.columns:
        return
    plt.figure(figsize=(7, 4))
    for eta, group in subset.groupby("eta"):
        plt.plot(group["time"], group["rmse"], marker="o", label=f"eta={eta:g}")
    plt.title("Residual RMSE Near Exercise Boundary")
    plt.xlabel("time")
    plt.ylabel("RMSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_training_domain(frame: Any, path: Path) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty or "distance_bucket" not in frame.columns:
        return
    latest_time = frame["time_idx"].max()
    subset = frame[frame["time_idx"] == latest_time]
    if subset.empty or "rmse" not in subset.columns:
        return
    plt.figure(figsize=(7, 4))
    plt.bar(subset["distance_bucket"].astype(str), subset["rmse"], color="#6b8f71")
    plt.title("Residual RMSE by Training-Domain Distance")
    plt.xlabel("Mahalanobis distance bucket")
    plt.ylabel("RMSE")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_pca(frame: Any, path: Path) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return
    subset = frame[frame["diagnostic"] == "pca_fit"]
    if subset.empty:
        return
    plt.figure(figsize=(7, 4))
    if "variance_reduction" in subset.columns:
        plt.plot(subset["time"], subset["variance_reduction"], marker="o", label="OOS variance reduction")
    if "explained_variance_ratio_sum" in subset.columns:
        plt.plot(subset["time"], subset["explained_variance_ratio_sum"], marker="s", label="curve PCA variance")
    plt.title("Residual Explained by Curve PCA Factors")
    plt.xlabel("time")
    plt.ylabel("ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
