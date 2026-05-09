"""Desk-legible reporting and diagnostics."""

from rates_hedging.reports.exercise_boundary import build_exercise_event_frame, exercise_region_label
from rates_hedging.reports.metrics import compute_hedging_metrics, expected_shortfall
from rates_hedging.reports.residual_diagnostics import build_residual_diagnostics_frame, build_risk_explain_frame

__all__ = [
    "build_exercise_event_frame",
    "build_residual_diagnostics_frame",
    "build_risk_explain_frame",
    "compute_hedging_metrics",
    "exercise_region_label",
    "expected_shortfall",
]
