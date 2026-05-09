from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from rates_hedging.analytics.plots import save_hedging_error_histogram
from rates_hedging.core.config import save_config


def save_run_outputs(
    *,
    output_dir: Path,
    config: Mapping[str, Any],
    metrics: dict[str, float],
    path_results: pd.DataFrame,
    sparse_trajectory: pd.DataFrame | None,
    position_trajectory: pd.DataFrame | None = None,
    exercise_summary: pd.DataFrame | None = None,
    training_diagnostics: pd.DataFrame | None = None,
    portfolio_ladder: pd.DataFrame | None = None,
    scenario_bundle_metadata: pd.DataFrame | None = None,
    hedge_universe_metadata: pd.DataFrame | None = None,
    solver_diagnostics: pd.DataFrame | None = None,
    residual_diagnostics: pd.DataFrame | None = None,
    exercise_boundary: pd.DataFrame | None = None,
    strategy_comparison: pd.DataFrame | None = None,
    risk_explain: pd.DataFrame | None = None,
    semistatic_boundary_weighting_summary: pd.DataFrame | None = None,
    semistatic_boundary_weighting_stage_records: Mapping[str, Mapping[str, Any]] | None = None,
    semistatic_instrument_universe_summary: pd.DataFrame | None = None,
    semistatic_instrument_stage_tables: Mapping[str, pd.DataFrame] | None = None,
    semistatic_instrument_stage_summaries: Mapping[str, Mapping[str, Any]] | None = None,
    save_plots: bool = True,
) -> None:
    """Persist experiment outputs using only packages available in this repo."""

    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.yaml")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)

    path_results.to_parquet(output_dir / "path_results.parquet", index=False, engine="pyarrow")
    if sparse_trajectory is not None:
        sparse_trajectory.to_parquet(output_dir / "sparse_trajectory.parquet", index=False, engine="pyarrow")
    if position_trajectory is not None:
        position_trajectory.to_parquet(output_dir / "position_trajectory.parquet", index=False, engine="pyarrow")
    if exercise_summary is not None:
        exercise_summary.to_parquet(output_dir / "exercise_summary.parquet", index=False, engine="pyarrow")
    if residual_diagnostics is not None:
        residual_diagnostics.to_parquet(output_dir / "residual_diagnostics.parquet", index=False, engine="pyarrow")
    if exercise_boundary is not None:
        exercise_boundary.to_parquet(output_dir / "exercise_boundary.parquet", index=False, engine="pyarrow")
    if strategy_comparison is not None:
        strategy_comparison.to_parquet(output_dir / "strategy_comparison.parquet", index=False, engine="pyarrow")
    if risk_explain is not None:
        risk_explain.to_parquet(output_dir / "risk_explain.parquet", index=False, engine="pyarrow")
    if training_diagnostics is not None:
        training_diagnostics.to_parquet(
            output_dir / "training_diagnostics.parquet",
            index=False,
            engine="pyarrow",
        )
    if portfolio_ladder is not None:
        portfolio_ladder.to_parquet(output_dir / "portfolio_ladder.parquet", index=False, engine="pyarrow")
    if scenario_bundle_metadata is not None:
        scenario_bundle_metadata.to_parquet(
            output_dir / "scenario_bundle_metadata.parquet",
            index=False,
            engine="pyarrow",
        )
    if solver_diagnostics is not None:
        solver_diagnostics.to_parquet(
            output_dir / "solver_diagnostics.parquet",
            index=False,
            engine="pyarrow",
        )
    if hedge_universe_metadata is not None:
        hedge_universe_metadata.to_parquet(
            output_dir / "hedge_universe_metadata.parquet",
            index=False,
            engine="pyarrow",
        )
    if semistatic_boundary_weighting_summary is not None:
        analysis_dir = output_dir / "analysis" / "semistatic_training"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        semistatic_boundary_weighting_summary.to_csv(
            analysis_dir / "boundary_weighting_summary.csv",
            index=False,
        )
    if semistatic_boundary_weighting_stage_records:
        analysis_dir = output_dir / "analysis" / "semistatic_training"
        analysis_dir.mkdir(parents=True, exist_ok=True)
        for record_name, record in semistatic_boundary_weighting_stage_records.items():
            path = analysis_dir / f"{record_name}.json"
            with path.open("w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2, sort_keys=True)
    if semistatic_instrument_universe_summary is not None:
        instrument_dir = output_dir / "analysis" / "semistatic_instruments"
        instrument_dir.mkdir(parents=True, exist_ok=True)
        semistatic_instrument_universe_summary.to_csv(
            instrument_dir / "instrument_universe_summary.csv",
            index=False,
        )
    if semistatic_instrument_stage_tables:
        instrument_dir = output_dir / "analysis" / "semistatic_instruments"
        instrument_dir.mkdir(parents=True, exist_ok=True)
        for table_name, table in semistatic_instrument_stage_tables.items():
            table.to_csv(instrument_dir / f"{table_name}.csv", index=False)
    if semistatic_instrument_stage_summaries:
        instrument_dir = output_dir / "analysis" / "semistatic_instruments"
        instrument_dir.mkdir(parents=True, exist_ok=True)
        for summary_name, summary in semistatic_instrument_stage_summaries.items():
            with (instrument_dir / f"{summary_name}.json").open("w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, sort_keys=True)
    if save_plots:
        save_hedging_error_histogram(
            path_results["hedging_error"].to_numpy(),
            output_dir / "plots" / "hedging_error_histogram.png",
        )
