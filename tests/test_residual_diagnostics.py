from __future__ import annotations

import numpy as np

from rates_hedging.reports.residual_analytics import (
    ResidualDiagnosticsConfig,
    ResidualDiagnosticsInput,
    compute_residual_increments,
    compute_residual_path,
    run_residual_diagnostics,
)


def test_residual_path_and_increments() -> None:
    reference = np.array([[3.0, 5.0], [4.0, 8.0]])
    portfolio = np.array([[1.0, 2.0], [5.0, 6.0]])

    residual = compute_residual_path(reference, portfolio)
    increments = compute_residual_increments(residual)

    np.testing.assert_allclose(residual, [[2.0, 3.0], [-1.0, 2.0]])
    np.testing.assert_allclose(increments, [[1.0], [3.0]])


def test_linear_hedgeability_reports_out_of_sample_variance_reduction() -> None:
    rng = np.random.default_rng(123)
    n_paths = 200
    n_times = 4
    d_h = rng.normal(size=(n_paths, n_times - 1, 2))
    beta = np.array([2.0, -0.5])
    d_r = np.einsum("nti,i->nt", d_h, beta) + 0.05 * rng.normal(size=(n_paths, n_times - 1))
    residual = np.column_stack([np.zeros(n_paths), np.cumsum(d_r, axis=1)])
    hedge_values = np.concatenate([np.zeros((n_paths, 1, 2)), np.cumsum(d_h, axis=1)], axis=1)

    report = run_residual_diagnostics(
        ResidualDiagnosticsInput(
            times=np.arange(n_times, dtype=float),
            reference_values=residual,
            semistatic_portfolio_values=np.zeros_like(residual),
            hedge_instrument_values=hedge_values,
        ),
        ResidualDiagnosticsConfig(test_size=0.25, random_seed=7, ridge_alpha=1.0e-10),
    )

    hedgeability = report["hedgeability_by_date"]
    assert hedgeability is not None
    assert float(hedgeability["variance_reduction"].min()) > 0.99


def test_missing_inputs_are_reported_cleanly() -> None:
    report = run_residual_diagnostics(
        ResidualDiagnosticsInput(hedging_errors=np.array([1.0, -2.0, 3.0])),
        ResidualDiagnosticsConfig(),
    )

    assert "reference_values or semistatic_portfolio_values" in report["summary"]["missing_inputs"]
    assert report["residual_by_date"].loc[0, "diagnostic"] == "terminal_residual"
