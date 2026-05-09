from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class HedgingRunResult:
    metrics: dict[str, float]
    path_results: pd.DataFrame
    sparse_trajectory: pd.DataFrame | None
    position_trajectory: pd.DataFrame | None = None
    exercise_summary: pd.DataFrame | None = None
    training_diagnostics: pd.DataFrame | None = None
    portfolio_ladder: pd.DataFrame | None = None
    scenario_bundle_metadata: pd.DataFrame | None = None
    solver_diagnostics: pd.DataFrame | None = None
    residual_diagnostics: pd.DataFrame | None = None
    exercise_boundary: pd.DataFrame | None = None
    strategy_comparison: pd.DataFrame | None = None
    risk_explain: pd.DataFrame | None = None
