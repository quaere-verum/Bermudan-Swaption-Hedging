"""Comparison helpers for shared-path hedge experiments."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from rates_hedging.accounting.results import HedgingRunResult
from rates_hedging.reports.strategy_comparison import metrics_comparison_frame
from rates_hedging.simulation.experiment import build_inner_model, build_strategy
from rates_hedging.simulation.runner import run_hedging_experiment


def compare_metric_dicts(metrics_by_case: Mapping[str, Mapping[str, float]]):
    """Build a comparison frame from already-run hedge metrics."""

    return metrics_comparison_frame(metrics_by_case)


@dataclass(frozen=True)
class StrategyComparisonResult:
    """Results from running multiple strategies on identical outer artifacts."""

    runs: dict[str, HedgingRunResult]
    metrics: pd.DataFrame
    path_results: pd.DataFrame | None = None
    residual_diagnostics: pd.DataFrame | None = None


@dataclass(frozen=True)
class ExerciseFocusedReport:
    """Exercise-window and boundary-region residual summaries."""

    timing_summary: pd.DataFrame
    boundary_region_summary: pd.DataFrame
    date_bucket_summary: pd.DataFrame


def run_strategy_comparison(
    *,
    target,
    hedge_instruments,
    inner_model,
    outer_artifacts,
    base_config: Mapping[str, Any],
    strategy_configs: Mapping[str, Mapping[str, Any]],
    output_dir: Path | None = None,
) -> StrategyComparisonResult:
    """Run multiple strategies on the same target, inner model, and outer paths."""

    runs: dict[str, HedgingRunResult] = {}
    for case_name, strategy_config in strategy_configs.items():
        config = deepcopy(dict(base_config))
        config["strategy"] = strategy_config
        case_output_dir = None if output_dir is None else output_dir / case_name
        runs[case_name] = run_hedging_experiment(
            target=target,
            hedge_instruments=list(hedge_instruments),
            strategy=build_strategy(strategy_config),
            inner_model=inner_model,
            outer_artifacts=outer_artifacts,
            config=config,
            output_dir=case_output_dir,
        )
    metrics = compare_metric_dicts({case_name: result.metrics for case_name, result in runs.items()})
    path_results = _concat_result_frame(runs, "path_results")
    residual_diagnostics = _concat_result_frame(runs, "residual_diagnostics")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics.to_parquet(output_dir / "strategy_comparison.parquet", index=False, engine="pyarrow")
        if path_results is not None:
            path_results.to_parquet(output_dir / "path_results.parquet", index=False, engine="pyarrow")
        if residual_diagnostics is not None:
            residual_diagnostics.to_parquet(output_dir / "residual_diagnostics.parquet", index=False, engine="pyarrow")
    return StrategyComparisonResult(
        runs=runs,
        metrics=metrics,
        path_results=path_results,
        residual_diagnostics=residual_diagnostics,
    )


def canonical_strategy_configs(
    *,
    rebalance_frequency: str = "monthly",
    retrain_times: list[float] | None = None,
    semi_static_training: Mapping[str, Any] | None = None,
    include_residual_overlay: bool = True,
) -> "OrderedDict[str, dict[str, Any]]":
    """Return the standard practitioner strategy comparison set."""

    retrain = [] if retrain_times is None else list(retrain_times)
    training = dict(semi_static_training or {})
    configs: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
    configs["no_hedge"] = {
        "name": "no_hedge",
        "rebalance_frequency": "every_time",
        "retrain_times": retrain,
    }
    configs["dynamic_delta"] = {
        "name": "parallel_delta_hedge",
        "rebalance_frequency": rebalance_frequency,
        "retrain_times": retrain,
        "bump": {"type": "parallel_zero_rate", "size": 1.0e-4},
    }
    configs["dynamic_delta_vega"] = {
        "name": "dynamic_delta_vega_hedge",
        "rebalance_frequency": rebalance_frequency,
        "retrain_times": retrain,
        "ridge": 1.0e-12,
    }
    configs["semi_static"] = {
        "name": "paper_semi_static_bond_option",
        "rebalance_frequency": "every_time",
        "retrain_times": retrain,
        "training": training,
    }
    if include_residual_overlay:
        configs["semi_static_residual_delta"] = {
            "name": "paper_semi_static_residual_delta",
            "rebalance_frequency": rebalance_frequency,
            "retrain_times": retrain,
            "ridge": 1.0e-10,
            "bump": {"type": "parallel_zero_rate", "size": 1.0e-4},
            "training": training,
        }
    return configs


def run_canonical_strategy_comparison(
    *,
    target,
    hedge_instruments,
    inner_model,
    outer_artifacts,
    base_config: Mapping[str, Any],
    output_dir: Path | None = None,
    rebalance_frequency: str = "monthly",
    semi_static_training: Mapping[str, Any] | None = None,
    include_residual_overlay: bool = True,
) -> StrategyComparisonResult:
    """Run no-hedge, dynamic, semi-static, and residual-overlay baselines on shared paths."""

    return run_strategy_comparison(
        target=target,
        hedge_instruments=hedge_instruments,
        inner_model=inner_model,
        outer_artifacts=outer_artifacts,
        base_config=base_config,
        strategy_configs=canonical_strategy_configs(
            rebalance_frequency=rebalance_frequency,
            semi_static_training=semi_static_training,
            include_residual_overlay=include_residual_overlay,
        ),
        output_dir=output_dir,
    )


def run_inner_outer_model_comparison(
    *,
    target,
    hedge_instruments,
    outer_artifacts_by_case: Mapping[str, Any],
    inner_model_configs: Mapping[str, Mapping[str, Any]],
    cases: Mapping[str, Mapping[str, Any]],
    base_config: Mapping[str, Any],
    output_dir: Path | None = None,
) -> StrategyComparisonResult:
    """Run configured inner/outer misspecification cases on shared artifacts per outer case."""

    runs: dict[str, HedgingRunResult] = {}
    for case_name, case in cases.items():
        inner_key = str(case["inner_model"])
        outer_key = str(case["outer_artifacts"])
        strategy_config = dict(case.get("strategy", base_config["strategy"]))
        config = deepcopy(dict(base_config))
        config["inner_model"] = dict(inner_model_configs[inner_key])
        config["strategy"] = strategy_config
        case_output_dir = None if output_dir is None else output_dir / case_name
        runs[case_name] = run_hedging_experiment(
            target=target,
            hedge_instruments=list(hedge_instruments),
            strategy=build_strategy(strategy_config),
            inner_model=build_inner_model(inner_model_configs[inner_key]),
            outer_artifacts=outer_artifacts_by_case[outer_key],
            config=config,
            output_dir=case_output_dir,
        )
    metrics = compare_metric_dicts({case_name: result.metrics for case_name, result in runs.items()})
    metrics["inner_model_case"] = [cases[case_name]["inner_model"] for case_name in metrics["case"]]
    metrics["outer_model_case"] = [cases[case_name]["outer_artifacts"] for case_name in metrics["case"]]
    path_results = _concat_result_frame(runs, "path_results")
    residual_diagnostics = _concat_result_frame(runs, "residual_diagnostics")
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics.to_parquet(output_dir / "strategy_comparison.parquet", index=False, engine="pyarrow")
        if path_results is not None:
            path_results.to_parquet(output_dir / "path_results.parquet", index=False, engine="pyarrow")
        if residual_diagnostics is not None:
            residual_diagnostics.to_parquet(output_dir / "residual_diagnostics.parquet", index=False, engine="pyarrow")
    return StrategyComparisonResult(
        runs=runs,
        metrics=metrics,
        path_results=path_results,
        residual_diagnostics=residual_diagnostics,
    )


def build_exercise_focused_report(result: HedgingRunResult) -> ExerciseFocusedReport:
    """Summarize residual risk by exercise timing, date bucket, and boundary region."""

    path_results = result.path_results.copy()
    if "exercised" in path_results.columns:
        path_results["exercise_timing_bucket"] = np.where(path_results["exercised"], "exercised", "not_exercised")
    else:
        path_results["exercise_timing_bucket"] = "terminal"
    timing_summary = _summary_by(path_results, ["exercise_timing_bucket"])

    residual = result.residual_diagnostics
    if residual is None or residual.empty:
        boundary_region_summary = pd.DataFrame()
        date_bucket_summary = pd.DataFrame()
    else:
        boundary_rows = residual[residual["diagnostic_type"] == "exercise_boundary"].copy()
        if boundary_rows.empty:
            boundary_region_summary = pd.DataFrame()
            date_bucket_summary = pd.DataFrame()
        else:
            boundary_region_summary = _summary_by(
                boundary_rows.rename(columns={"diagnostic_time": "time"}),
                ["diagnostic_time_idx", "time", "exercise_region_label"],
            )
            date_bucket_summary = _summary_by(
                boundary_rows.rename(columns={"diagnostic_time": "time"}),
                ["diagnostic_time_idx", "time"],
            )
    return ExerciseFocusedReport(
        timing_summary=timing_summary,
        boundary_region_summary=boundary_region_summary,
        date_bucket_summary=date_bucket_summary,
    )


def write_exercise_focused_report(report: ExerciseFocusedReport, output_dir: Path) -> None:
    """Persist exercise-focused workflow summaries."""

    output_dir.mkdir(parents=True, exist_ok=True)
    report.timing_summary.to_parquet(output_dir / "exercise_timing_summary.parquet", index=False, engine="pyarrow")
    report.boundary_region_summary.to_parquet(
        output_dir / "boundary_region_residual_summary.parquet",
        index=False,
        engine="pyarrow",
    )
    report.date_bucket_summary.to_parquet(
        output_dir / "date_bucket_tail_summary.parquet",
        index=False,
        engine="pyarrow",
    )


def _concat_result_frame(runs: Mapping[str, HedgingRunResult], attribute: str) -> pd.DataFrame | None:
    frames = []
    for case_name, result in runs.items():
        frame = getattr(result, attribute)
        if frame is None:
            continue
        tagged = frame.copy()
        tagged["case"] = case_name
        frames.append(tagged)
    return pd.concat(frames, ignore_index=True) if frames else None


def _summary_by(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in frame.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {column: value for column, value in zip(group_columns, keys, strict=True)}
        loss = group["loss"].to_numpy(dtype=np.float64)
        residual = group.get("hedge_residual", group["loss"]).to_numpy(dtype=np.float64)
        row.update(
            {
                "path_count": int(group.shape[0]),
                "mean_loss": float(np.mean(loss)),
                "rmse_residual": float(np.sqrt(np.mean(residual * residual))),
                "mean_abs_residual": float(np.mean(np.abs(residual))),
                "var95_loss": float(np.quantile(loss, 0.95)),
                "es95_loss": _expected_shortfall(loss, 0.95),
            }
        )
        if "exercise_indicator" in group.columns:
            row["exercise_rate"] = float(group["exercise_indicator"].mean())
        if "boundary_distance" in group.columns:
            row["mean_abs_boundary_distance"] = float(group["boundary_distance"].abs().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _expected_shortfall(loss: np.ndarray, level: float) -> float:
    if loss.size == 0:
        return float("nan")
    var = float(np.quantile(loss, level))
    tail = loss[loss >= var]
    return float(np.mean(tail)) if tail.size else var


__all__ = [
    "ExerciseFocusedReport",
    "StrategyComparisonResult",
    "build_exercise_focused_report",
    "canonical_strategy_configs",
    "compare_metric_dicts",
    "run_canonical_strategy_comparison",
    "run_inner_outer_model_comparison",
    "run_strategy_comparison",
    "write_exercise_focused_report",
]
