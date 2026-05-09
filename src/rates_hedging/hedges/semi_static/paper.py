from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from rates_hedging.core.artifacts import OuterSimulationArtifacts
from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.hedges.interfaces import BaseHedgeStrategy, StrategyMonitorEvent
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.instruments.bond import ZeroCouponBond, ZeroCouponBondOption
from rates_hedging.hedges.semi_static.ladder import SemiStaticPortfolioStep
from rates_hedging.hedges.semi_static.training import BermudanTrainingResult
from rates_hedging.hedges.semi_static.universe import build_stage_instrument_universe, stage_instrument_values
from rates_hedging.hedges.semi_static.deployment import (
    active_ladder_step_index,
    format_instrument_float,
    ladder_positions_for_step,
)
from rates_hedging.hedges.semi_static.diagnostics import (
    SemiStaticFitDiagnostics,
    compute_boundary_weights,
    weight_summary as _weight_summary,
    weighted_mse as _weighted_mse,
)
from rates_hedging.markets.adapters.hw1f import require_hull_white_state
from rates_hedging.models.inner.affine_gaussian import AffineGaussianInnerModel

def _build_input_indices(n_hidden: int, n_features: int) -> np.ndarray:
    return np.arange(n_hidden, dtype=np.int64) % n_features


def _initialize_network(
    *,
    n_hidden: int,
    option_type: str,
    rng: np.random.Generator,
    warm_start: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if warm_start is not None:
        w1, b, w2 = warm_start
        return w1.copy(), b.copy(), w2.copy()
    if option_type == "payer":
        w1 = rng.uniform(0.0, 1.0, size=n_hidden)
        b = rng.uniform(-1.0, 0.0, size=n_hidden)
    else:
        w1 = -rng.uniform(0.0, 1.0, size=n_hidden)
        b = rng.uniform(0.0, 1.0, size=n_hidden)
    w2 = rng.uniform(-1.0, 1.0, size=n_hidden)
    return w1, b, w2


def _adamax_update(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    u: np.ndarray,
    *,
    step: int,
    learning_rate: float,
    beta1: float,
    beta2: float,
    eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = beta1 * m + (1.0 - beta1) * grad
    u = np.maximum(beta2 * u, np.abs(grad))
    step_size = learning_rate / (1.0 - beta1**step)
    param = param - step_size * m / (u + eps)
    return param, m, u


def _weighted_linear_fit(
    design: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    l2: float,
    l1: float,
    allow_short_positions: bool,
    max_abs_weight: float | None,
) -> np.ndarray:
    x = np.asarray(design, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.shape[1] == 0:
        return np.empty(0, dtype=np.float64)
    sqrt_w = np.sqrt(np.maximum(w, 0.0))
    xw = x * sqrt_w[:, None]
    yw = y * sqrt_w
    if not allow_short_positions:
        from scipy.optimize import lsq_linear

        upper = np.inf if max_abs_weight is None else float(max_abs_weight)
        result = lsq_linear(xw, yw, bounds=(0.0, upper), lsmr_tol="auto")
        beta = np.asarray(result.x, dtype=np.float64)
    else:
        u, singular_values, vt = np.linalg.svd(xw, full_matrices=False)
        if singular_values.size == 0:
            beta = np.zeros(x.shape[1], dtype=np.float64)
        else:
            alpha = max(float(l2), 0.0)
            shrink = singular_values / (singular_values * singular_values + alpha)
            beta = vt.T @ (shrink * (u.T @ yw))
        if l1 > 0.0:
            beta = np.sign(beta) * np.maximum(np.abs(beta) - float(l1), 0.0)
        if max_abs_weight is not None:
            beta = np.clip(beta, -float(max_abs_weight), float(max_abs_weight))
    return beta


def _standardized_svd_ridge_fit(
    design: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    *,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    metadata: pd.DataFrame,
    candidate_indices: np.ndarray,
    alpha_grid: list[float],
    std_floor: float,
    tune_ridge: bool,
    max_abs_weight: float | None,
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    """
    Fit an explicit semi-static portfolio with standardized SVD ridge.

    Non-intercept instrument columns are standardized using training paths only.
    A stage cash/ZCB column, when present, carries the fitted intercept so the
    saved coefficients remain real hedge-book quantities.
    """

    x_all = np.asarray(design, dtype=np.float64)
    y_all = np.asarray(targets, dtype=np.float64)
    w_all = np.asarray(weights, dtype=np.float64)
    beta = np.zeros(x_all.shape[1], dtype=np.float64)
    if candidate_indices.size == 0:
        return beta, {}, []

    candidate_indices = np.asarray(candidate_indices, dtype=np.int64)
    candidate_meta = metadata.iloc[candidate_indices].reset_index(drop=True)
    cash_locs = np.where(candidate_meta.get("component", pd.Series([], dtype=str)).astype(str).to_numpy() == "cash")[0]
    intercept_local = int(cash_locs[0]) if cash_locs.size else None
    feature_local = np.asarray([idx for idx in range(candidate_indices.size) if idx != intercept_local], dtype=np.int64)
    if feature_local.size == 0 and intercept_local is None:
        return beta, {}, []

    train_x_features = x_all[train_indices][:, candidate_indices[feature_local]] if feature_local.size else np.empty((train_indices.size, 0))
    means = train_x_features.mean(axis=0) if feature_local.size else np.empty(0, dtype=np.float64)
    stds = train_x_features.std(axis=0) if feature_local.size else np.empty(0, dtype=np.float64)
    keep_feature_local_mask = stds > float(std_floor)
    dropped_records: list[dict[str, Any]] = []
    if feature_local.size:
        for local_feature_idx, keep in zip(feature_local, keep_feature_local_mask, strict=True):
            if not keep:
                real_idx = int(candidate_indices[int(local_feature_idx)])
                dropped_records.append(_prune_record(metadata, real_idx, "near_zero_standardized_std"))
    kept_feature_local = feature_local[keep_feature_local_mask]
    means = means[keep_feature_local_mask]
    stds = stds[keep_feature_local_mask]

    def standardized_design(rows: np.ndarray) -> np.ndarray:
        parts = []
        if intercept_local is not None:
            parts.append(np.ones((rows.size, 1), dtype=np.float64))
        if kept_feature_local.size:
            raw = x_all[rows][:, candidate_indices[kept_feature_local]]
            parts.append((raw - means[None, :]) / stds[None, :])
        if not parts:
            return np.empty((rows.size, 0), dtype=np.float64)
        return np.column_stack(parts)

    x_train_std = standardized_design(train_indices)
    x_val_std = standardized_design(validation_indices) if validation_indices.size else np.empty((0, x_train_std.shape[1]))
    y_train = y_all[train_indices]
    y_val = y_all[validation_indices] if validation_indices.size else np.empty(0, dtype=np.float64)
    w_train = np.maximum(w_all[train_indices], 0.0)
    w_val = np.maximum(w_all[validation_indices], 0.0) if validation_indices.size else np.empty(0, dtype=np.float64)
    sqrt_w = np.sqrt(w_train)
    xw = x_train_std * sqrt_w[:, None]
    yw = y_train * sqrt_w
    singular_values = np.linalg.svd(xw, compute_uv=False) if xw.size else np.empty(0, dtype=np.float64)
    trace = float(np.sum(xw * xw))
    p = max(int(xw.shape[1]), 1)
    lambda_scale = trace / p if trace > 0.0 else 1.0
    alphas = [float(alpha) for alpha in alpha_grid] if alpha_grid else [0.0]
    if not tune_ridge:
        alphas = [alphas[0]]

    fit_records: list[dict[str, float]] = []
    best = None
    for alpha in alphas:
        ridge_lambda = max(float(alpha) * lambda_scale, 0.0)
        coef_std = _svd_ridge_coefficients(xw, yw, ridge_lambda)
        train_errors = x_train_std @ coef_std - y_train
        if validation_indices.size:
            validation_errors = x_val_std @ coef_std - y_val
            score = _weighted_mse(validation_errors, w_val)
        else:
            validation_errors = np.empty(0, dtype=np.float64)
            score = _weighted_mse(train_errors, w_train)
        edf = float(np.sum((singular_values * singular_values) / (singular_values * singular_values + ridge_lambda))) if singular_values.size else 0.0
        record = {
            "alpha": float(alpha),
            "lambda": float(ridge_lambda),
            "train_mse": _weighted_mse(train_errors),
            "weighted_train_mse": _weighted_mse(train_errors, w_train),
            "validation_mse": _weighted_mse(validation_errors) if validation_errors.size else np.nan,
            "weighted_validation_mse": _weighted_mse(validation_errors, w_val) if validation_errors.size else np.nan,
            "score": float(score),
            "effective_degrees_of_freedom": edf,
        }
        fit_records.append(record)
        if best is None or score < best["score"]:
            best = {**record, "coef_std": coef_std}

    assert best is not None
    coef_std = np.asarray(best["coef_std"], dtype=np.float64)
    cursor = 0
    intercept = 0.0
    if intercept_local is not None:
        intercept = float(coef_std[cursor])
        cursor += 1
    if kept_feature_local.size:
        gamma = coef_std[cursor:]
        real_feature_indices = candidate_indices[kept_feature_local]
        real_feature_beta = gamma / stds
        beta[real_feature_indices] = real_feature_beta
        intercept -= float(np.sum(gamma * means / stds))
    if intercept_local is not None:
        beta[int(candidate_indices[intercept_local])] += intercept
    elif abs(intercept) > 0.0:
        dropped_records.append({"candidate_index": -1, "reason": "unmapped_intercept", "intercept": intercept})
    if max_abs_weight is not None:
        beta = np.clip(beta, -float(max_abs_weight), float(max_abs_weight))

    selected_fit = x_all @ beta
    diagnostics = {
        "solver": "standardized_svd_ridge",
        "standardize_design": True,
        "tune_ridge": bool(tune_ridge),
        "selected_alpha": float(best["alpha"]),
        "selected_lambda": float(best["lambda"]),
        "lambda_scale": float(lambda_scale),
        "condition_number_before_ridge": _condition_number_from_singular_values(singular_values),
        "singular_values": singular_values.tolist(),
        "effective_degrees_of_freedom": float(best["effective_degrees_of_freedom"]),
        "train_mse_by_alpha": [float(record["train_mse"]) for record in fit_records],
        "validation_mse_by_alpha": [float(record["validation_mse"]) for record in fit_records],
        "alpha_grid": [float(record["alpha"]) for record in fit_records],
        "lambda_grid": [float(record["lambda"]) for record in fit_records],
        "n_standardized_columns": int(kept_feature_local.size),
        "n_near_zero_std_dropped": int(len([r for r in dropped_records if r.get("reason") == "near_zero_standardized_std"])),
        "feature_means": means.tolist(),
        "feature_stds": stds.tolist(),
        "intercept_quantity": float(intercept),
        "fitted_values": selected_fit,
    }
    return beta, diagnostics, dropped_records


def _svd_ridge_coefficients(xw: np.ndarray, yw: np.ndarray, ridge_lambda: float) -> np.ndarray:
    if xw.shape[1] == 0:
        return np.empty(0, dtype=np.float64)
    if xw.shape[0] == 0:
        return np.zeros(xw.shape[1], dtype=np.float64)
    u, singular_values, vt = np.linalg.svd(xw, full_matrices=False)
    if singular_values.size == 0:
        return np.zeros(xw.shape[1], dtype=np.float64)
    shrink = singular_values / (singular_values * singular_values + max(float(ridge_lambda), 0.0))
    return vt.T @ (shrink * (u.T @ yw))


def _condition_number_from_singular_values(singular_values: np.ndarray) -> float:
    s = np.asarray(singular_values, dtype=np.float64)
    positive = s[s > 1.0e-14]
    if positive.size == 0:
        return float("inf")
    return float(np.max(positive) / np.min(positive))


def _prune_design_matrix(
    design: np.ndarray,
    metadata: pd.DataFrame,
    *,
    min_price: float,
    variance_floor: float,
    duplicate_correlation: float,
    max_instruments: int | None,
) -> tuple[np.ndarray, pd.DataFrame, list[dict[str, Any]]]:
    if design.shape[1] == 0:
        return np.empty(0, dtype=np.int64), metadata.copy(), []
    keep = np.ones(design.shape[1], dtype=bool)
    reasons: list[dict[str, Any]] = []
    variances = np.var(design, axis=0)
    low_price = np.mean(np.abs(design) < min_price, axis=0) > 0.95
    low_variance = variances < variance_floor
    for idx in range(design.shape[1]):
        component = str(metadata.iloc[idx].get("component", "")) if not metadata.empty and idx < len(metadata) else ""
        if component == "cash":
            continue
        reason = None
        if low_price[idx]:
            reason = "low_price"
        elif low_variance[idx]:
            reason = "low_variance"
        if reason is not None:
            keep[idx] = False
            reasons.append(_prune_record(metadata, idx, reason))

    kept_indices = np.where(keep)[0].tolist()
    duplicate_drop: set[int] = set()
    if len(kept_indices) > 1:
        centered = design[:, kept_indices] - np.mean(design[:, kept_indices], axis=0, keepdims=True)
        norms = np.linalg.norm(centered, axis=0)
        for local_i, idx_i in enumerate(kept_indices):
            if idx_i in duplicate_drop or norms[local_i] <= 1.0e-14:
                continue
            for local_j in range(local_i + 1, len(kept_indices)):
                idx_j = kept_indices[local_j]
                if idx_j in duplicate_drop or norms[local_j] <= 1.0e-14:
                    continue
                corr = float(np.dot(centered[:, local_i], centered[:, local_j]) / (norms[local_i] * norms[local_j]))
                if abs(corr) >= duplicate_correlation:
                    duplicate_drop.add(idx_j)
                    reasons.append(
                        _prune_record(metadata, idx_j, "duplicate_column", duplicate_of=int(idx_i), correlation=corr)
                    )
        if duplicate_drop:
            keep[list(duplicate_drop)] = False

    if max_instruments is not None and np.count_nonzero(keep) > int(max_instruments):
        kept = np.where(keep)[0]
        order = kept[np.argsort(variances[kept])[::-1]]
        selected = set(order[: int(max_instruments)].tolist())
        for idx in kept:
            if int(idx) not in selected:
                keep[idx] = False
                reasons.append(_prune_record(metadata, int(idx), "max_instruments_per_stage"))

    used_indices = np.where(keep)[0]
    pruned_metadata = metadata.copy()
    pruned_metadata["pruned"] = True
    pruned_metadata["prune_reason"] = ""
    pruned_metadata.loc[used_indices, "pruned"] = False
    for record in reasons:
        pruned_metadata.loc[int(record["candidate_index"]), "prune_reason"] = record["reason"]
    return used_indices.astype(np.int64), pruned_metadata, reasons


def _prune_record(metadata: pd.DataFrame, idx: int, reason: str, **extra) -> dict[str, Any]:
    record = {"candidate_index": int(idx), "reason": reason}
    if not metadata.empty and idx < len(metadata):
        record["instrument_id"] = metadata.iloc[idx].get("instrument_id", "")
    record.update(extra)
    return record


def _condition_number(design: np.ndarray) -> float:
    if design.size == 0 or design.shape[1] == 0:
        return float("nan")
    singular_values = np.linalg.svd(design, compute_uv=False)
    if singular_values.size == 0 or singular_values[-1] <= 0.0:
        return float("inf")
    return float(singular_values[0] / singular_values[-1])


def _stage_config_value(
    config: dict[str, Any],
    key: str,
    step_index: int,
    global_default: float,
) -> float:
    by_stage = config.get(f"{key}_by_stage")
    if by_stage is not None:
        values = list(by_stage)
        if step_index < len(values) and values[step_index] is not None:
            return float(values[step_index])
    return float(config.get(key, global_default))


def _train_validation_indices(
    n_samples: int,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    all_indices = np.arange(n_samples, dtype=np.int64)
    if validation_fraction <= 0.0:
        return all_indices, np.empty(0, dtype=np.int64)
    n_validation = int(round(validation_fraction * n_samples))
    n_validation = min(max(n_validation, 1), n_samples - 1)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_samples)
    validation = np.sort(order[:n_validation])
    train = np.sort(order[n_validation:])
    return train, validation


def _fit_local_relu_network(
    *,
    features: np.ndarray,
    targets: np.ndarray,
    input_indices: np.ndarray,
    option_type: str,
    n_epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    warm_start: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    rng = np.random.default_rng(seed)
    n_hidden = input_indices.shape[0]
    w1, b, w2 = _initialize_network(
        n_hidden=n_hidden,
        option_type=option_type,
        rng=rng,
        warm_start=warm_start,
    )
    mw1 = np.zeros_like(w1)
    mb = np.zeros_like(b)
    mw2 = np.zeros_like(w2)
    uw1 = np.zeros_like(w1)
    ub = np.zeros_like(b)
    uw2 = np.zeros_like(w2)

    selected_all = features[:, input_indices]
    hidden_all = np.maximum(w1[None, :] * selected_all + b[None, :], 0.0)
    prediction_all = hidden_all @ w2
    initial_mse = _weighted_mse(prediction_all - targets, sample_weights)

    beta1 = 0.9
    beta2 = 0.999
    eps = 1.0e-8
    adamax_step = 0
    sample_count = features.shape[0]

    for _ in range(n_epochs):
        order = rng.permutation(sample_count)
        for batch_start in range(0, sample_count, batch_size):
            batch_idx = order[batch_start : batch_start + batch_size]
            batch_features = features[batch_idx]
            batch_targets = targets[batch_idx]
            batch_weights = None if sample_weights is None else sample_weights[batch_idx]
            selected = batch_features[:, input_indices]
            pre_activation = w1[None, :] * selected + b[None, :]
            hidden = np.maximum(pre_activation, 0.0)
            prediction = hidden @ w2
            error = prediction - batch_targets
            if batch_weights is None:
                grad_prediction = 2.0 * error / max(batch_idx.shape[0], 1)
            else:
                weight_denom = max(float(np.sum(batch_weights)), 1.0e-14)
                grad_prediction = 2.0 * batch_weights * error / weight_denom
            grad_w2 = hidden.T @ grad_prediction
            grad_pre_activation = grad_prediction[:, None] * w2[None, :] * (pre_activation > 0.0)
            grad_w1 = np.sum(grad_pre_activation * selected, axis=0)
            grad_b = np.sum(grad_pre_activation, axis=0)

            adamax_step += 1
            w1, mw1, uw1 = _adamax_update(
                w1,
                grad_w1,
                mw1,
                uw1,
                step=adamax_step,
                learning_rate=learning_rate,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
            )
            b, mb, ub = _adamax_update(
                b,
                grad_b,
                mb,
                ub,
                step=adamax_step,
                learning_rate=learning_rate,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
            )
            w2, mw2, uw2 = _adamax_update(
                w2,
                grad_w2,
                mw2,
                uw2,
                step=adamax_step,
                learning_rate=learning_rate,
                beta1=beta1,
                beta2=beta2,
                eps=eps,
            )

    hidden_all = np.maximum(w1[None, :] * selected_all + b[None, :], 0.0)
    prediction_all = hidden_all @ w2
    final_mse = _weighted_mse(prediction_all - targets, sample_weights)
    return w1, b, w2, initial_mse, final_mse


def _select_feature_bond_maturities(
    *,
    exercise_time: float,
    configured_maturities: np.ndarray,
    n_features: int,
) -> np.ndarray:
    valid = configured_maturities[configured_maturities > exercise_time + 1.0e-12]
    if valid.shape[0] < n_features:
        raise ValueError(
            f"Need at least {n_features} hedge bond maturities beyond exercise time {exercise_time}, "
            f"got {valid.shape[0]}."
        )
    return valid[:n_features]


def _decompose_portfolio(
    *,
    step_index: int,
    start_time: float,
    exercise_time: float,
    feature_bond_maturities: np.ndarray,
    input_indices: np.ndarray,
    raw_w1: np.ndarray,
    raw_b: np.ndarray,
    raw_w2: np.ndarray,
    feature_means: np.ndarray,
    feature_stds: np.ndarray,
    target_std: float,
    diagnostics: SemiStaticFitDiagnostics,
) -> SemiStaticPortfolioStep:
    safe_feature_stds = np.where(np.abs(feature_stds) > 1.0e-14, feature_stds, 1.0)
    scaled_w1 = raw_w1 / safe_feature_stds[input_indices]
    scaled_b = raw_b - raw_w1 * feature_means[input_indices] / safe_feature_stds[input_indices]
    scaled_w2 = target_std * raw_w2

    bond_units: dict[float, float] = {}
    option_types: list[str] = []
    option_expiries: list[float] = []
    option_bond_maturities: list[float] = []
    option_strikes: list[float] = []
    option_quantities: list[float] = []

    for idx, (w1_value, b_value, w2_value) in enumerate(zip(scaled_w1, scaled_b, scaled_w2, strict=True)):
        feature_maturity = float(feature_bond_maturities[input_indices[idx]])
        if w1_value > 0.0 and b_value > 0.0:
            bond_units[feature_maturity] = bond_units.get(feature_maturity, 0.0) + w2_value * w1_value
            bond_units[exercise_time] = bond_units.get(exercise_time, 0.0) + w2_value * b_value
        elif w1_value > 0.0 and b_value < 0.0:
            option_types.append("call")
            option_expiries.append(exercise_time)
            option_bond_maturities.append(feature_maturity)
            option_strikes.append(-b_value / w1_value)
            option_quantities.append(w2_value * w1_value)
        elif w1_value < 0.0 and b_value > 0.0:
            option_types.append("put")
            option_expiries.append(exercise_time)
            option_bond_maturities.append(feature_maturity)
            option_strikes.append(b_value / (-w1_value))
            option_quantities.append(-w2_value * w1_value)

    if bond_units:
        maturities = np.asarray(sorted(bond_units), dtype=np.float64)
        quantities = np.asarray([bond_units[maturity] for maturity in maturities], dtype=np.float64)
    else:
        maturities = np.empty(0, dtype=np.float64)
        quantities = np.empty(0, dtype=np.float64)

    return SemiStaticPortfolioStep(
        step_index=step_index,
        start_time=float(start_time),
        exercise_time=float(exercise_time),
        feature_bond_maturities=np.asarray(feature_bond_maturities, dtype=np.float64),
        input_indices=np.asarray(input_indices, dtype=np.int64),
        raw_w1=np.asarray(raw_w1, dtype=np.float64),
        raw_b=np.asarray(raw_b, dtype=np.float64),
        raw_w2=np.asarray(raw_w2, dtype=np.float64),
        feature_means=np.asarray(feature_means, dtype=np.float64),
        feature_stds=np.asarray(feature_stds, dtype=np.float64),
        target_std=float(target_std),
        bond_maturities=maturities,
        bond_quantities=quantities,
        option_types=option_types,
        option_expiries=np.asarray(option_expiries, dtype=np.float64),
        option_bond_maturities=np.asarray(option_bond_maturities, dtype=np.float64),
        option_strikes=np.asarray(option_strikes, dtype=np.float64),
        option_quantities=np.asarray(option_quantities, dtype=np.float64),
        diagnostics=diagnostics,
    )


def _create_explicit_portfolio_step(
    *,
    step_index: int,
    start_time: float,
    exercise_time: float,
    sample_state: MarketStateBatch,
    target,
    inner_model: AffineGaussianInnerModel,
    anchor_state: MarketStateBatch,
    targets: np.ndarray,
    exercise_values: np.ndarray,
    continuation_values: np.ndarray,
    weights: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    universe_config: dict[str, Any],
    diagnostics: SemiStaticFitDiagnostics,
) -> SemiStaticPortfolioStep:
    universe = build_stage_instrument_universe(
        config=universe_config,
        step_index=step_index,
        start_time=start_time,
        exercise_time=exercise_time,
        target=target,
        anchor_state=anchor_state,
        inner_model=inner_model,
    )
    if not universe.instruments:
        raise ValueError("Rich semi-static instrument universe produced no candidate instruments.")
    design_all = stage_instrument_values(
        universe.instruments,
        valuation_time=exercise_time,
        state=sample_state,
        inner_model=inner_model,
        settlement_aware=True,
    )
    used_indices, metadata, prune_reasons = _prune_design_matrix(
        design_all[train_indices],
        universe.metadata,
        min_price=float(universe_config.get("min_price", 1.0e-8)),
        variance_floor=float(universe_config.get("variance_floor", 1.0e-12)),
        duplicate_correlation=float(universe_config.get("duplicate_correlation", 0.999999)),
        max_instruments=universe_config.get("max_instruments_per_stage"),
    )
    if used_indices.size == 0:
        raise ValueError("All rich semi-static candidate instruments were pruned.")
    regularization = dict(universe_config.get("regularization", {}))
    constraints = dict(universe_config.get("constraints", {}))
    l2 = float(regularization.get("l2", 1.0e-8 if regularization.get("enabled", True) else 0.0))
    l1 = float(regularization.get("l1", 0.0))
    solver = str(universe_config.get("regression_solver", "standardized_svd_ridge"))
    if solver == "standardized_svd_ridge":
        ridge_config = dict(universe_config.get("ridge_tuning", {}))
        quantities, solver_diagnostics, std_drop_reasons = _standardized_svd_ridge_fit(
            design_all,
            targets,
            weights,
            train_indices=train_indices,
            validation_indices=validation_indices,
            metadata=metadata,
            candidate_indices=used_indices,
            alpha_grid=[
                float(alpha)
                for alpha in ridge_config.get(
                    "alpha_grid",
                    [1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2, 1.0, 1.0e2],
                )
            ],
            std_floor=float(universe_config.get("standardization_std_floor", 1.0e-12)),
            tune_ridge=bool(ridge_config.get("enabled", True)),
            max_abs_weight=constraints.get("max_abs_weight"),
        )
        prune_reasons = prune_reasons + std_drop_reasons
        used_indices = np.where(np.abs(quantities) > 0.0)[0].astype(np.int64)
    else:
        beta_used = _weighted_linear_fit(
            design_all[train_indices][:, used_indices],
            targets[train_indices],
            weights[train_indices],
            l2=l2,
            l1=l1,
            allow_short_positions=bool(constraints.get("allow_short_positions", True)),
            max_abs_weight=constraints.get("max_abs_weight"),
        )
        quantities = np.zeros(design_all.shape[1], dtype=np.float64)
        quantities[used_indices] = beta_used
        solver_diagnostics = {
            "solver": "plain_svd_ridge",
            "selected_alpha": np.nan,
            "selected_lambda": l2,
            "condition_number_before_ridge": _condition_number(design_all[train_indices][:, used_indices]),
            "singular_values": np.linalg.svd(design_all[train_indices][:, used_indices], compute_uv=False).tolist(),
            "effective_degrees_of_freedom": np.nan,
            "standardize_design": False,
            "tune_ridge": False,
        }
    fitted = design_all @ quantities
    train_errors = fitted[train_indices] - targets[train_indices]
    validation_errors = fitted[validation_indices] - targets[validation_indices]
    boundary_distances = continuation_values - exercise_values
    near_mask = (
        np.abs(boundary_distances[validation_indices]) <= diagnostics.boundary_eta
        if validation_indices.size and np.isfinite(diagnostics.boundary_eta)
        else np.zeros(validation_indices.size, dtype=bool)
    )
    metadata["fitted_weight"] = quantities
    metadata["abs_fitted_weight"] = np.abs(quantities)
    metadata["used_in_fit"] = False
    metadata.loc[used_indices, "used_in_fit"] = True
    for record in prune_reasons:
        candidate_idx = int(record.get("candidate_index", -1))
        if 0 <= candidate_idx < len(metadata):
            metadata.loc[candidate_idx, "pruned"] = True
            metadata.loc[candidate_idx, "prune_reason"] = record.get("reason", "")
    type_counts = metadata.loc[used_indices, "instrument_class"].value_counts().to_dict()
    largest = (
        metadata.loc[used_indices]
        .assign(abs_fitted_weight=lambda frame: np.abs(frame["fitted_weight"]))
        .sort_values("abs_fitted_weight", ascending=False)
        .head(10)[
            [
                "instrument_id",
                "instrument_class",
                "component",
                "option_type",
                "expiry",
                "maturity",
                "strike",
                "fitted_weight",
            ]
        ]
        .to_dict(orient="records")
    )
    fit_summary = {
        "step_index": int(step_index),
        "start_time": float(start_time),
        "exercise_time": float(exercise_time),
        "universe_name": universe_config.get("name", "rich_swaption_grid"),
        "n_candidate_instruments": int(len(universe.instruments)),
        "n_used_instruments": int(used_indices.size),
        "instrument_type_counts": type_counts,
        "condition_number": float(solver_diagnostics.get("condition_number_before_ridge", np.nan)),
        "condition_number_before_ridge": float(solver_diagnostics.get("condition_number_before_ridge", np.nan)),
        "selected_alpha": float(solver_diagnostics.get("selected_alpha", np.nan)),
        "selected_lambda": float(solver_diagnostics.get("selected_lambda", np.nan)),
        "lambda_scale": float(solver_diagnostics.get("lambda_scale", np.nan)),
        "effective_degrees_of_freedom": float(solver_diagnostics.get("effective_degrees_of_freedom", np.nan)),
        "singular_values": solver_diagnostics.get("singular_values", []),
        "alpha_grid": solver_diagnostics.get("alpha_grid", []),
        "lambda_grid": solver_diagnostics.get("lambda_grid", []),
        "train_mse_by_alpha": solver_diagnostics.get("train_mse_by_alpha", []),
        "validation_mse_by_alpha": solver_diagnostics.get("validation_mse_by_alpha", []),
        "solver": solver_diagnostics.get("solver", solver),
        "standardize_design": bool(solver_diagnostics.get("standardize_design", False)),
        "tune_ridge": bool(solver_diagnostics.get("tune_ridge", False)),
        "n_standardized_columns": int(solver_diagnostics.get("n_standardized_columns", 0)),
        "n_near_zero_std_dropped": int(solver_diagnostics.get("n_near_zero_std_dropped", 0)),
        "gross_abs_position": float(np.sum(np.abs(quantities))),
        "mae": float(np.mean(np.abs(fitted - targets))),
        "train_mse": _weighted_mse(train_errors),
        "weighted_train_mse": _weighted_mse(train_errors, weights[train_indices]),
        "validation_mse": _weighted_mse(validation_errors),
        "weighted_validation_mse": _weighted_mse(
            validation_errors,
            weights[validation_indices] if validation_indices.size else None,
        ),
        "near_boundary_validation_mse": (
            _weighted_mse(validation_errors[near_mask]) if near_mask.size and np.any(near_mask) else np.nan
        ),
        "l2": l2,
        "l1": l1,
        "boundary_weighting_used": diagnostics.boundary_weighting_used,
        "boundary_eta": diagnostics.boundary_eta,
        "lambda_boundary": diagnostics.lambda_boundary,
        "largest_abs_positions": largest,
        "n_pruned": int(len(prune_reasons)),
        "prune_reasons": prune_reasons,
    }
    return SemiStaticPortfolioStep(
        step_index=step_index,
        start_time=float(start_time),
        exercise_time=float(exercise_time),
        feature_bond_maturities=np.empty(0, dtype=np.float64),
        input_indices=np.empty(0, dtype=np.int64),
        raw_w1=np.empty(0, dtype=np.float64),
        raw_b=np.empty(0, dtype=np.float64),
        raw_w2=np.empty(0, dtype=np.float64),
        feature_means=np.empty(0, dtype=np.float64),
        feature_stds=np.empty(0, dtype=np.float64),
        target_std=1.0,
        bond_maturities=np.empty(0, dtype=np.float64),
        bond_quantities=np.empty(0, dtype=np.float64),
        option_types=[],
        option_expiries=np.empty(0, dtype=np.float64),
        option_bond_maturities=np.empty(0, dtype=np.float64),
        option_strikes=np.empty(0, dtype=np.float64),
        option_quantities=np.empty(0, dtype=np.float64),
        diagnostics=diagnostics,
        explicit_instruments=tuple(universe.instruments),
        explicit_quantities=quantities,
        explicit_metadata=metadata,
        instrument_fit_summary=fit_summary,
    )


def train_bermudan_swaption_semi_static(
    *,
    target: BermudanSwaption,
    state: MarketStateBatch,
    inner_model: AffineGaussianInnerModel,
    training_config: dict[str, Any],
) -> BermudanTrainingResult:
    hull_white_state = require_hull_white_state(state)

    exercise_times = np.asarray(target.exercise_times, dtype=np.float64)
    configured_maturities = np.asarray(
        training_config.get("hedge_bond_maturities", [target.underlying_swap.maturity_time]),
        dtype=np.float64,
    )
    n_hidden = int(training_config.get("hidden_nodes", 64))
    n_inner_paths = int(training_config.get("training_paths", 20_000))
    n_epochs = int(training_config.get("n_epochs", 300))
    batch_size = int(training_config.get("batch_size", 32))
    learning_rate = float(training_config.get("learning_rate", 2.0e-4))
    seed = int(training_config.get("seed", 123))
    boundary_weighting_config = dict(training_config.get("boundary_weighting", {}))
    boundary_weighting_enabled = bool(boundary_weighting_config.get("enabled", False))
    validation_fraction = float(
        training_config.get(
            "validation_fraction",
            boundary_weighting_config.get("validation_fraction", 0.2 if boundary_weighting_enabled else 0.0),
        )
    )
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1).")
    universe_config = dict(training_config.get("instrument_universe", {}))
    universe_name = universe_config.get("name")
    use_explicit_universe = universe_name not in {None, "vanilla", "vanilla_bond_option"}

    anchor_state = inner_model.state_from_factor_values(
        time=state.time,
        factor_values=hull_white_state.factor_values[0:1, :],
        curve_node_times=state.curve_node_times,
        path_indices=np.asarray([0], dtype=np.int64),
        cash_numeraire=np.asarray([state.cash_numeraire[0]], dtype=np.float64),
    )
    simulated = inner_model.simulate_monitor_factor_paths(
        anchor_state,
        horizon_times=exercise_times,
        n_paths=n_inner_paths,
        seed=seed,
    )[0]

    states_by_date: list[MarketStateBatch] = []
    exercise_values_by_date: list[np.ndarray] = []
    for date_idx, exercise_time in enumerate(exercise_times):
        factors = simulated[:, date_idx, :]
        sample_state = inner_model.state_from_factor_values(
            time=float(exercise_time),
            factor_values=factors,
            curve_node_times=state.curve_node_times,
            path_indices=np.arange(n_inner_paths, dtype=np.int64),
            cash_numeraire=np.ones(n_inner_paths, dtype=np.float64),
        )
        states_by_date.append(sample_state)
        exercise_values_by_date.append(
            target.immediate_exercise_value_batch(float(exercise_time), sample_state, inner_model)
        )

    continuation_values_by_date: list[np.ndarray] = [
        np.zeros(n_inner_paths, dtype=np.float64) for _ in exercise_times
    ]
    fit_diagnostics_by_date: list[SemiStaticFitDiagnostics] = []
    portfolio_ladder: list[SemiStaticPortfolioStep | None] = [None for _ in exercise_times]

    value_next = np.maximum(exercise_values_by_date[-1], 0.0)
    warm_start: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    for step_index in range(exercise_times.shape[0] - 1, -1, -1):
        exercise_time = float(exercise_times[step_index])
        start_time = float(state.time if step_index == 0 else exercise_times[step_index - 1])
        sample_state = states_by_date[step_index]
        targets = value_next
        continuation_for_weights = continuation_values_by_date[step_index]
        exercise_for_weights = exercise_values_by_date[step_index]
        train_indices, validation_indices = _train_validation_indices(
            n_inner_paths,
            validation_fraction,
            seed + 10_000 + step_index,
        )
        weights = np.ones(n_inner_paths, dtype=np.float64)
        stage_lambda = float(boundary_weighting_config.get("lambda_boundary", 0.0))
        stage_eta = float(boundary_weighting_config.get("eta_boundary", np.nan))
        if boundary_weighting_enabled:
            stage_lambda = _stage_config_value(
                boundary_weighting_config,
                "lambda_boundary",
                step_index,
                float(boundary_weighting_config.get("lambda_boundary", 5.0)),
            )
            stage_eta = _stage_config_value(
                boundary_weighting_config,
                "eta_boundary",
                step_index,
                float(boundary_weighting_config.get("eta_boundary", 1_000_000.0)),
            )
            weights = compute_boundary_weights(
                continuation_for_weights,
                exercise_for_weights,
                lambda_boundary=stage_lambda,
                eta_boundary=stage_eta,
                max_weight=boundary_weighting_config.get("max_weight"),
                normalize=bool(boundary_weighting_config.get("normalize", True)),
            )
        target_std = max(float(targets[train_indices].std()), 1.0)
        weight_summary = _weight_summary(weights)

        if use_explicit_universe:
            diagnostics = SemiStaticFitDiagnostics(
                step_index=step_index,
                exercise_time=exercise_time,
                start_time=start_time,
                mae=np.nan,
                mse=np.nan,
                initial_mse=_weighted_mse(targets[train_indices] - np.mean(targets[train_indices])) / target_std**2,
                n_samples=n_inner_paths,
                n_hidden=0,
                n_epochs=0,
                batch_size=batch_size,
                learning_rate=learning_rate,
                feature_means=np.empty(0, dtype=np.float64),
                feature_stds=np.empty(0, dtype=np.float64),
                target_std=target_std,
                boundary_weighting_used=boundary_weighting_enabled,
                weight_min=weight_summary["weight_min"],
                weight_mean=weight_summary["weight_mean"],
                weight_max=weight_summary["weight_max"],
                effective_sample_size=weight_summary["effective_sample_size"],
                fraction_weight_gt_2=weight_summary["fraction_weight_gt_2"],
                fraction_weight_gt_5=weight_summary["fraction_weight_gt_5"],
                boundary_eta=stage_eta if boundary_weighting_enabled else np.nan,
                lambda_boundary=stage_lambda if boundary_weighting_enabled else 0.0,
                validation_fraction=validation_fraction,
            )
            step = _create_explicit_portfolio_step(
                step_index=step_index,
                start_time=start_time,
                exercise_time=exercise_time,
                sample_state=sample_state,
                target=target,
                inner_model=inner_model,
                anchor_state=anchor_state,
                targets=targets,
                exercise_values=exercise_for_weights,
                continuation_values=continuation_for_weights,
                weights=weights,
                train_indices=train_indices,
                validation_indices=validation_indices,
                universe_config=universe_config,
                diagnostics=diagnostics,
            )
            fit_summary = step.instrument_fit_summary or {}
            diagnostics = replace(
                diagnostics,
                mae=float(fit_summary.get("mae", np.nan)),
                mse=float(fit_summary.get("train_mse", np.nan)) / target_std**2,
                unweighted_train_mse=float(fit_summary.get("train_mse", np.nan)),
                weighted_train_mse=float(fit_summary.get("weighted_train_mse", np.nan)),
                unweighted_validation_mse=float(fit_summary.get("validation_mse", np.nan)),
                weighted_validation_mse=float(fit_summary.get("weighted_validation_mse", np.nan)),
                near_boundary_validation_mse=float(fit_summary.get("near_boundary_validation_mse", np.nan)),
            )
            step = replace(step, diagnostics=diagnostics)
            portfolio_ladder[step_index] = step
            fit_diagnostics_by_date.append(diagnostics)
            warm_start = None
            if step_index > 0:
                continuation = step.price_batch(states_by_date[step_index - 1], inner_model)
                continuation_values_by_date[step_index - 1] = continuation
                value_next = np.maximum(continuation, exercise_values_by_date[step_index - 1])
            continue

        feature_bond_maturities = _select_feature_bond_maturities(
            exercise_time=exercise_time,
            configured_maturities=configured_maturities,
            n_features=inner_model.n_factors,
        )
        features = inner_model.bond_price_batch(
            exercise_time,
            sample_state,
            feature_bond_maturities,
        )
        feature_means = features[train_indices].mean(axis=0)
        feature_stds = features[train_indices].std(axis=0)
        safe_feature_stds = np.where(feature_stds > 1.0e-12, feature_stds, 1.0)
        features_norm = (features - feature_means[None, :]) / safe_feature_stds[None, :]
        targets_norm = targets / target_std
        input_indices = _build_input_indices(n_hidden=n_hidden, n_features=feature_bond_maturities.shape[0])

        raw_w1, raw_b, raw_w2, initial_mse, final_mse = _fit_local_relu_network(
            features=features_norm[train_indices],
            targets=targets_norm[train_indices],
            input_indices=input_indices,
            option_type=target.option_type,
            n_epochs=n_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            seed=seed + step_index,
            warm_start=warm_start,
            sample_weights=weights[train_indices] if boundary_weighting_enabled else None,
        )
        warm_start = (raw_w1, raw_b, raw_w2)

        fitted_targets = target_std * (
            np.maximum(raw_w1[None, :] * features_norm[:, input_indices] + raw_b[None, :], 0.0) @ raw_w2
        )
        train_errors = fitted_targets[train_indices] - targets[train_indices]
        validation_errors = fitted_targets[validation_indices] - targets[validation_indices]
        validation_weights = weights[validation_indices] if validation_indices.size else None
        boundary_distances = continuation_for_weights - exercise_for_weights
        near_boundary_validation_mask = (
            np.abs(boundary_distances[validation_indices]) <= stage_eta
            if boundary_weighting_enabled and validation_indices.size
            else np.zeros(validation_indices.size, dtype=bool)
        )
        diagnostics = SemiStaticFitDiagnostics(
            step_index=step_index,
            exercise_time=exercise_time,
            start_time=start_time,
            mae=float(np.mean(np.abs(fitted_targets - targets))),
            mse=final_mse,
            initial_mse=initial_mse,
            n_samples=n_inner_paths,
            n_hidden=n_hidden,
            n_epochs=n_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            feature_means=feature_means,
            feature_stds=safe_feature_stds,
            target_std=target_std,
            boundary_weighting_used=boundary_weighting_enabled,
            weight_min=weight_summary["weight_min"],
            weight_mean=weight_summary["weight_mean"],
            weight_max=weight_summary["weight_max"],
            effective_sample_size=weight_summary["effective_sample_size"],
            fraction_weight_gt_2=weight_summary["fraction_weight_gt_2"],
            fraction_weight_gt_5=weight_summary["fraction_weight_gt_5"],
            unweighted_train_mse=_weighted_mse(train_errors),
            weighted_train_mse=_weighted_mse(
                train_errors,
                weights[train_indices] if boundary_weighting_enabled else None,
            ),
            unweighted_validation_mse=_weighted_mse(validation_errors),
            weighted_validation_mse=_weighted_mse(validation_errors, validation_weights),
            near_boundary_validation_mse=(
                _weighted_mse(validation_errors[near_boundary_validation_mask])
                if near_boundary_validation_mask.size and np.any(near_boundary_validation_mask)
                else np.nan
            ),
            boundary_eta=stage_eta if boundary_weighting_enabled else np.nan,
            lambda_boundary=stage_lambda if boundary_weighting_enabled else 0.0,
            validation_fraction=validation_fraction,
        )
        step = _decompose_portfolio(
            step_index=step_index,
            start_time=start_time,
            exercise_time=exercise_time,
            feature_bond_maturities=feature_bond_maturities,
            input_indices=input_indices,
            raw_w1=raw_w1,
            raw_b=raw_b,
            raw_w2=raw_w2,
            feature_means=feature_means,
            feature_stds=safe_feature_stds,
            target_std=target_std,
            diagnostics=diagnostics,
        )
        portfolio_ladder[step_index] = step
        fit_diagnostics_by_date.append(diagnostics)

        if step_index > 0:
            continuation = step.price_batch(states_by_date[step_index - 1], inner_model)
            continuation_values_by_date[step_index - 1] = continuation
            value_next = np.maximum(continuation, exercise_values_by_date[step_index - 1])

    ladder = [step for step in portfolio_ladder if step is not None]
    fit_diagnostics_by_date.sort(key=lambda item: item.step_index)
    direct_price = float(ladder[0].price_batch(anchor_state, inner_model)[0])
    return BermudanTrainingResult(
        direct_price=direct_price,
        portfolio_ladder=ladder,
        continuation_values_by_date=continuation_values_by_date,
        exercise_values_by_date=exercise_values_by_date,
        fit_diagnostics_by_date=fit_diagnostics_by_date,
    )


class PaperSemiStaticBondOptionStrategy(BaseHedgeStrategy):
    """Paper benchmark strategy using a time-zero-trained bond-option portfolio ladder."""

    name = "paper_semi_static_bond_option"
    category = "semi_static"
    requires_training = True
    generates_hedge_instruments_flag = True
    diagnostics_tables = (
        "portfolio_ladder",
        "semistatic_boundary_weighting_summary",
        "semistatic_instrument_universe_summary",
    )

    def __init__(self, training_config: dict[str, Any] | None = None) -> None:
        self.training_config = training_config or {}
        self.training_result: BermudanTrainingResult | None = None
        self._generated_instruments: list = []
        self._ladder_positions: np.ndarray | None = None
        self._hedge_universe_metadata: pd.DataFrame | None = None

    def on_train_time(
        self,
        *,
        time_idx: int,
        target,
        hedge_instruments,
        state: MarketStateBatch,
        inner_model,
        outer_artifacts: OuterSimulationArtifacts,
    ) -> None:
        del hedge_instruments, outer_artifacts
        if time_idx != 0 or self.training_result is not None:
            return
        if not isinstance(target, BermudanSwaption):
            raise ValueError("Paper semi-static strategy requires a BermudanSwaption target.")
        if not isinstance(inner_model, AffineGaussianInnerModel):
            raise ValueError("Paper semi-static strategy requires an affine-Gaussian inner model.")
        self.training_result = train_bermudan_swaption_semi_static(
            target=target,
            state=state,
            inner_model=inner_model,
            training_config=self.training_config,
        )
        self._build_generated_hedge_book()

    def initialize_batch(self, target, hedge_instruments, state, inner_model) -> np.ndarray:
        del target, inner_model
        return ladder_positions_for_step(
            n_paths=state.n_paths,
            n_hedge_instruments=len(hedge_instruments),
            ladder_positions=self._ladder_positions,
            step_index=0,
        )

    def rebalance_batch(
        self,
        time_idx,
        target,
        hedge_instruments,
        state,
        inner_model,
        current_positions,
    ) -> np.ndarray:
        del time_idx, target, inner_model, current_positions
        step_index = self._active_step_index_after_time(state.time)
        return ladder_positions_for_step(
            n_paths=state.n_paths,
            n_hedge_instruments=len(hedge_instruments),
            ladder_positions=self._ladder_positions,
            step_index=step_index,
        )

    def initial_target_premium_batch(self, state: MarketStateBatch) -> np.ndarray | None:
        if self.training_result is None:
            return None
        return np.full(state.n_paths, self.training_result.direct_price, dtype=np.float64)

    def initial_hedge_cost_batch(
        self,
        state: MarketStateBatch,
        inner_model: AffineGaussianInnerModel,
    ) -> np.ndarray:
        del inner_model
        return np.zeros(state.batch_shape, dtype=np.float64)

    def generated_hedge_instruments(self) -> list:
        return list(self._generated_instruments)

    def hedge_universe_metadata_frame(self) -> pd.DataFrame | None:
        return None if self._hedge_universe_metadata is None else self._hedge_universe_metadata.copy()

    def monitor_event_batch(
        self,
        *,
        time_idx: int,
        target: BermudanSwaption,
        state: MarketStateBatch,
        inner_model: AffineGaussianInnerModel,
        active_mask: np.ndarray,
    ) -> StrategyMonitorEvent:
        if self.training_result is None:
            raise ValueError("Semi-static strategy must be trained before monitor processing.")
        exercise_matches = np.where(np.isclose(target.exercise_times, state.time, atol=1.0e-10))[0]
        if exercise_matches.size == 0:
            raise ValueError(f"time_idx={time_idx} with state.time={state.time} is not a Bermudan exercise date.")
        step_index = int(exercise_matches[0])

        exercise_value = target.immediate_exercise_value_batch(state.time, state, inner_model)
        continuation_cost = np.zeros(state.n_paths, dtype=np.float64)
        if step_index < len(self.training_result.portfolio_ladder) - 1:
            continuation_cost = self.training_result.portfolio_ladder[step_index + 1].price_batch(state, inner_model)
            exercise_mask = active_mask & (exercise_value >= continuation_cost)
            continuation_cost = np.where(active_mask & ~exercise_mask, continuation_cost, 0.0)
        else:
            exercise_mask = active_mask & (exercise_value >= 0.0)

        target_settlement_value = np.where(exercise_mask, exercise_value, 0.0)
        return StrategyMonitorEvent(
            active_mask=active_mask.copy(),
            exercise_mask=exercise_mask,
            target_settlement_value=target_settlement_value,
            exercise_value=exercise_value,
            continuation_value=continuation_cost,
            boundary_distance=continuation_cost - exercise_value,
        )

    def export_training_tables(self) -> dict[str, pd.DataFrame]:
        if self.training_result is None:
            return {}
        tables: dict[str, Any] = {
            "training_diagnostics": self.training_result.training_diagnostics_frame(),
            "portfolio_ladder": self.training_result.portfolio_ladder_frame(),
            "semistatic_boundary_weighting_summary": self.training_result.boundary_weighting_frame(),
            "semistatic_boundary_weighting_stage_records": self.training_result.boundary_weighting_stage_records(),
        }
        instrument_summary = self.training_result.semistatic_instrument_universe_summary_frame()
        if not instrument_summary.empty:
            tables["semistatic_instrument_universe_summary"] = instrument_summary
            tables["semistatic_instrument_stage_tables"] = self.training_result.semistatic_instrument_stage_tables()
            tables["semistatic_instrument_stage_summaries"] = self.training_result.semistatic_instrument_stage_summaries()
        return tables

    def _active_step_index_after_time(self, time: float) -> int | None:
        return active_ladder_step_index(self.training_result, time)

    @staticmethod
    def _format_float(value: float) -> str:
        return format_instrument_float(value)

    def _build_generated_hedge_book(self) -> None:
        if self.training_result is None:
            return
        instruments: list = []
        rows: list[dict[str, Any]] = []
        ladder_positions: list[np.ndarray] = []
        for step in self.training_result.portfolio_ladder:
            row_entries: list[float] = []
            for term_idx, (maturity, quantity) in enumerate(
                zip(step.bond_maturities, step.bond_quantities, strict=True)
            ):
                instrument_id = (
                    f"paper_step{step.step_index}_bond_"
                    f"mat{self._format_float(float(maturity))}_term{term_idx}"
                )
                instruments.append(
                    ZeroCouponBond(
                        instrument_id=instrument_id,
                        maturity_time=float(maturity),
                        notional=1.0,
                    )
                )
                row_entries.append(float(quantity))
                rows.append(
                    {
                        "instrument_id": instrument_id,
                        "source": "paper_semi_static",
                        "step_index": step.step_index,
                        "term_type": "bond",
                        "maturity": float(maturity),
                        "expiry": np.nan,
                        "strike": np.nan,
                        "quantity": float(quantity),
                    }
                )
            for term_idx, (option_type, expiry, maturity, strike, quantity) in enumerate(
                zip(
                    step.option_types,
                    step.option_expiries,
                    step.option_bond_maturities,
                    step.option_strikes,
                    step.option_quantities,
                    strict=True,
                )
            ):
                instrument_id = (
                    f"paper_step{step.step_index}_{option_type}_"
                    f"exp{self._format_float(float(expiry))}_"
                    f"mat{self._format_float(float(maturity))}_"
                    f"k{self._format_float(float(strike))}_term{term_idx}"
                )
                instruments.append(
                    ZeroCouponBondOption(
                        instrument_id=instrument_id,
                        expiry_time=float(expiry),
                        bond_maturity_time=float(maturity),
                        strike=float(strike),
                        option_type=option_type,
                        notional=1.0,
                    )
                )
                row_entries.append(float(quantity))
                rows.append(
                    {
                        "instrument_id": instrument_id,
                        "source": "paper_semi_static",
                        "step_index": step.step_index,
                        "term_type": option_type,
                        "maturity": float(maturity),
                        "expiry": float(expiry),
                        "strike": float(strike),
                        "quantity": float(quantity),
                    }
                )
            if step.explicit_quantities.size and step.explicit_metadata is not None:
                for term_idx, (instrument, quantity) in enumerate(
                    zip(step.explicit_instruments, step.explicit_quantities, strict=True)
                ):
                    row = step.explicit_metadata.iloc[term_idx].to_dict()
                    instruments.append(instrument)
                    row_entries.append(float(quantity))
                    rows.append(
                        {
                            "instrument_id": getattr(instrument, "instrument_id", f"explicit_{step.step_index}_{term_idx}"),
                            "source": "paper_semi_static_rich",
                            "step_index": step.step_index,
                            "term_type": row.get("instrument_class", "explicit"),
                            "component": row.get("component"),
                            "option_type": row.get("option_type"),
                            "maturity": row.get("maturity", np.nan),
                            "expiry": row.get("expiry", np.nan),
                            "strike": row.get("strike", np.nan),
                            "quantity": float(quantity),
                        }
                    )
            ladder_positions.append(np.asarray(row_entries, dtype=np.float64))

        total_instruments = len(instruments)
        matrix = np.zeros((len(ladder_positions), total_instruments), dtype=np.float64)
        cursor = 0
        for step_index, row in enumerate(ladder_positions):
            matrix[step_index, cursor : cursor + row.shape[0]] = row
            cursor += row.shape[0]

        self._generated_instruments = instruments
        self._ladder_positions = matrix
        self._hedge_universe_metadata = pd.DataFrame(rows)
