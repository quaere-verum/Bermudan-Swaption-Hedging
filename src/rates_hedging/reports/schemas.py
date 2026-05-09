"""Standard report filenames and lightweight schema validation."""

from __future__ import annotations

import pandas as pd

STANDARD_REPORT_FILES = (
    "metrics.json",
    "path_results.parquet",
    "exercise_summary.parquet",
    "exercise_boundary.parquet",
    "residual_diagnostics.parquet",
    "strategy_comparison.parquet",
    "risk_explain.parquet",
)

REQUIRED_REPORT_COLUMNS: dict[str, tuple[str, ...]] = {
    "path_results.parquet": (
        "path_id",
        "target_premium",
        "terminal_wealth_before_target_settlement",
        "target_settlement_value",
        "terminal_wealth_after_target_settlement",
        "hedging_error",
        "loss",
        "total_transaction_costs",
        "n_rebalances",
    ),
    "exercise_summary.parquet": (
        "path_id",
        "exercised",
        "exercise_time_idx",
        "exercise_time",
        "target_settlement_value",
    ),
    "exercise_boundary.parquet": (
        "path_id",
        "time_idx",
        "time",
        "strategy_label",
        "inner_model_label",
        "outer_model_label",
        "exercise_value",
        "continuation_value",
        "boundary_distance",
        "exercise_region_label",
        "exercise_indicator",
    ),
    "residual_diagnostics.parquet": (
        "path_id",
        "strategy_label",
        "inner_model_label",
        "outer_model_label",
        "diagnostic_type",
        "hedging_error",
        "loss",
        "hedge_residual",
    ),
    "strategy_comparison.parquet": (
        "case",
        "mean_hedging_error",
        "rmse_hedging_error",
        "var_95_loss",
        "es_95_loss",
    ),
    "risk_explain.parquet": (
        "path_id",
        "strategy_label",
        "inner_model_label",
        "outer_model_label",
        "explain_component",
        "pnl_explain_value",
    ),
}


def validate_report_frame(report_name: str, frame: pd.DataFrame) -> None:
    """Validate required columns for a standard report frame."""

    try:
        required = REQUIRED_REPORT_COLUMNS[report_name]
    except KeyError as exc:
        raise ValueError(f"Unknown standard report frame: {report_name!r}") from exc
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{report_name} is missing required columns: {missing}")


__all__ = ["REQUIRED_REPORT_COLUMNS", "STANDARD_REPORT_FILES", "validate_report_frame"]
