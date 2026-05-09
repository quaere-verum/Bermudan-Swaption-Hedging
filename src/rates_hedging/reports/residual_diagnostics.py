"""Residual-risk diagnostics for standard hedge reports."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rates_hedging.reports.residual_analytics import *  # noqa: F403


def build_residual_diagnostics_frame(
    *,
    path_results: pd.DataFrame,
    exercise_boundary: pd.DataFrame | None = None,
    strategy_label: str,
    inner_model_label: str,
    outer_model_label: str,
) -> pd.DataFrame:
    """Build desk-legible residual diagnostics from standard run outputs.

    Convention
    ----------
    ``hedge_residual`` equals ``loss = -hedging_error`` under the short-target
    convention, so positive residual/loss is bad for the hedge seller.
    """

    base = path_results.copy()
    base["strategy_label"] = strategy_label
    base["inner_model_label"] = inner_model_label
    base["outer_model_label"] = outer_model_label
    base["diagnostic_time_idx"] = base.get("exercise_time_idx", -1)
    base["diagnostic_time"] = base.get("exercise_time", np.nan)
    base["diagnostic_type"] = "terminal"
    base["hedge_residual"] = base["loss"]
    base["hedge_residual_abs"] = base["hedge_residual"].abs()
    base["tail_loss_es95_member"] = _tail_member(base["loss"].to_numpy(dtype=np.float64), 0.95)
    terminal_columns = [
        "path_id",
        "strategy_label",
        "inner_model_label",
        "outer_model_label",
        "diagnostic_type",
        "diagnostic_time_idx",
        "diagnostic_time",
        "hedging_error",
        "loss",
        "hedge_residual",
        "hedge_residual_abs",
        "tail_loss_es95_member",
        "target_premium",
        "target_settlement_value",
        "terminal_wealth_before_target_settlement",
        "terminal_wealth_after_target_settlement",
        "total_transaction_costs",
        "n_rebalances",
    ]
    optional = ["exercised", "exercise_time_idx", "exercise_time"]
    terminal = base[[column for column in terminal_columns + optional if column in base.columns]]

    if exercise_boundary is None or exercise_boundary.empty:
        return terminal

    boundary = exercise_boundary.copy()
    boundary["diagnostic_type"] = "exercise_boundary"
    boundary = boundary.merge(
        terminal[["path_id", "hedging_error", "loss", "hedge_residual", "hedge_residual_abs", "tail_loss_es95_member"]],
        on="path_id",
        how="left",
    )
    boundary = boundary.rename(columns={"time_idx": "diagnostic_time_idx", "time": "diagnostic_time"})
    ordered = [
        "path_id",
        "strategy_label",
        "inner_model_label",
        "outer_model_label",
        "diagnostic_type",
        "diagnostic_time_idx",
        "diagnostic_time",
        "exercise_value",
        "continuation_value",
        "boundary_distance",
        "exercise_region_label",
        "exercise_indicator",
        "active",
        "policy_target_settlement_value",
        "realized_target_settlement_value",
        "hedging_error",
        "loss",
        "hedge_residual",
        "hedge_residual_abs",
        "tail_loss_es95_member",
    ]
    return pd.concat([terminal, boundary[[column for column in ordered if column in boundary.columns]]], ignore_index=True)


def build_risk_explain_frame(
    *,
    path_results: pd.DataFrame,
    residual_diagnostics: pd.DataFrame,
    strategy_label: str,
    inner_model_label: str,
    outer_model_label: str,
) -> pd.DataFrame:
    """Build a compact default risk-explain frame for every run."""

    terminal = residual_diagnostics[residual_diagnostics["diagnostic_type"] == "terminal"].copy()
    if terminal.empty:
        terminal = path_results.copy()
        terminal["hedge_residual"] = terminal["loss"]
        terminal["hedge_residual_abs"] = terminal["hedge_residual"].abs()
    return pd.DataFrame(
        {
            "path_id": terminal["path_id"],
            "strategy_label": strategy_label,
            "inner_model_label": inner_model_label,
            "outer_model_label": outer_model_label,
            "explain_component": "terminal_residual",
            "pnl_explain_value": terminal["hedge_residual"],
            "absolute_pnl_explain_value": terminal["hedge_residual_abs"],
            "loss": terminal["loss"],
            "hedging_error": terminal["hedging_error"],
        }
    )


def _tail_member(loss: np.ndarray, level: float) -> np.ndarray:
    if loss.size == 0:
        return np.zeros(0, dtype=bool)
    threshold = float(np.quantile(loss, level))
    return loss >= threshold
