from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR = REPO_ROOT / "docs" / "readme_assets" / "generate_readme_assets.py"


FIGURE_STEMS = (
    "loss_distribution",
    "strategy_tail_comparison",
    "misspecification_seed_robustness",
    "exercise_boundary_scatter",
    "semistatic_ladder_training",
    "tail_frontier",
    "model_risk_heatmap",
    "pnl_explain_summary",
    "boundary_risk_summary",
)


def test_readme_asset_generator_quick_profile_outputs_and_cleans_runs(tmp_path: Path) -> None:
    asset_dir = tmp_path / "readme_assets"

    _run_generator(
        asset_dir,
        "--profile",
        "quick",
        "--n-paths",
        "small",
        "--training-paths",
        "small",
        "--epochs",
        "small",
        "--seed-sweep",
        "606",
    )

    for stem in FIGURE_STEMS:
        assert (asset_dir / "figures" / f"{stem}.png").is_file()
        assert (asset_dir / "figures" / f"{stem}.svg").is_file()

    for stem in (
        "tail_metrics",
        "robustness_metrics",
        "calibration_diagnostics",
        "semistatic_ladder",
        "case_study_summary",
        "hedge_policy_metrics",
        "model_risk_matrix",
        "pnl_explain_summary",
        "boundary_risk_summary",
        "residual_hedgeability",
    ):
        assert (asset_dir / f"{stem}.csv").is_file()
        assert (asset_dir / f"{stem}.md").is_file()

    for filename in (
        "mini_writeup.md",
        "readme_section.md",
        "boundary_path_diagnostics.csv",
        "manifest.json",
        "case_study_manifest.json",
    ):
        assert (asset_dir / filename).is_file()

    _assert_columns(
        asset_dir / "tail_metrics.csv",
        {
            "view",
            "case",
            "label",
            "n_paths",
            "var95_loss_mm",
            "es95_loss_mm",
            "es99_loss_mm",
            "rmse_mm",
            "mae_mm",
            "exercise_rate_pct",
            "mean_rebalances",
            "mean_transaction_cost_mm",
        },
    )
    _assert_columns(
        asset_dir / "robustness_metrics.csv",
        {"seed", "view", "case", "label", "es95_loss_mm", "es99_loss_mm", "rmse_mm", "mae_mm"},
    )
    _assert_columns(
        asset_dir / "calibration_diagnostics.csv",
        {"model", "measure", "curve_nodes", "swaption_surface", "physical_drift", "calibration"},
    )
    _assert_columns(
        asset_dir / "semistatic_ladder.csv",
        {"step_index", "exercise_time", "instrument_family", "quantity", "notional_equivalent_mm"},
    )
    _assert_columns(
        asset_dir / "boundary_path_diagnostics.csv",
        {"path_id", "case", "loss_mm", "min_abs_boundary_distance_mm", "tail_loss_es95_member"},
    )
    _assert_columns(
        asset_dir / "case_study_summary.csv",
        {"metric", "value", "unit", "interpretation"},
    )
    _assert_columns(
        asset_dir / "hedge_policy_metrics.csv",
        {
            "policy",
            "label",
            "category",
            "rebalance_frequency",
            "es95_loss_mm",
            "es99_loss_mm",
            "mean_rebalances",
            "overlay_check",
        },
    )
    _assert_columns(
        asset_dir / "model_risk_matrix.csv",
        {
            "case",
            "label",
            "inner_model",
            "outer_model",
            "median_es95_loss_mm",
            "p10_es95_loss_mm",
            "p90_es95_loss_mm",
        },
    )
    _assert_columns(
        asset_dir / "pnl_explain_summary.csv",
        {
            "component",
            "interval_kind",
            "bucket_name",
            "rmse_residual_pnl_mm",
            "mean_explained_pnl_mm",
            "mean_abs_bucket_pnl_mm",
        },
    )
    _assert_columns(
        asset_dir / "boundary_risk_summary.csv",
        {
            "exercise_time",
            "exercise_region_label",
            "boundary_bucket",
            "path_count",
            "es95_loss_mm",
            "tail_member_rate_pct",
        },
    )
    _assert_columns(
        asset_dir / "residual_hedgeability.csv",
        {"factor_set", "variance_reduction_pct", "condition_number", "effective_rank"},
    )

    pnl_explain = pd.read_csv(asset_dir / "pnl_explain_summary.csv")
    assert {"level", "slope", "curvature"}.issubset(set(pnl_explain["bucket_name"]))

    assert not (asset_dir / "fresh_runs").exists()


def test_readme_asset_generator_keep_runs_preserves_raw_runs(tmp_path: Path) -> None:
    asset_dir = tmp_path / "readme_assets_keep"

    _run_generator(
        asset_dir,
        "--profile",
        "quick",
        "--n-paths",
        "small",
        "--training-paths",
        "small",
        "--epochs",
        "small",
        "--seed-sweep",
        "707",
        "--keep-runs",
    )

    assert (asset_dir / "fresh_runs").is_dir()


def _run_generator(asset_dir: Path, *args: str) -> None:
    subprocess.run(
        [sys.executable, str(GENERATOR), *args, "--asset-dir", str(asset_dir)],
        cwd=REPO_ROOT,
        check=True,
    )


def _assert_columns(path: Path, columns: set[str]) -> None:
    frame = pd.read_csv(path)
    assert not frame.empty
    assert columns.issubset(frame.columns)
