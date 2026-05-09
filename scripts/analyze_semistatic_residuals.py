from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rates_hedging.reports.residual_analytics import (  # noqa: E402
    ResidualDiagnosticsConfig,
    ResidualDiagnosticsInput,
    run_residual_diagnostics,
    write_residual_diagnostics_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze residual risks after a semi-static Bermudan hedge.")
    parser.add_argument("--run-dir", required=True, help="Completed hedging run directory.")
    parser.add_argument("--output-dir", default=None, help="Optional diagnostics output directory.")
    parser.add_argument("--ridge-alpha", type=float, default=1.0e-8)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--random-seed", type=int, default=12345)
    parser.add_argument("--boundary-eta", nargs="*", type=float, default=[0.0, 10_000.0, 50_000.0, 100_000.0])
    parser.add_argument("--n-pca-components", type=int, default=3)
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    output_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir / "analysis" / "residual_diagnostics"

    config = ResidualDiagnosticsConfig(
        ridge_alpha=float(args.ridge_alpha),
        test_size=float(args.test_size),
        random_seed=int(args.random_seed),
        boundary_eta=tuple(float(x) for x in args.boundary_eta),
        n_pca_components=int(args.n_pca_components),
    )
    inputs = load_completed_run_inputs(run_dir)
    report = run_residual_diagnostics(inputs, config)
    write_residual_diagnostics_report(report, output_dir, times=inputs.times, boundary_eta=config.boundary_eta)
    print(json.dumps({"output_dir": str(output_dir), "missing_inputs": report["summary"]["missing_inputs"]}, indent=2))


def load_completed_run_inputs(run_dir: Path) -> ResidualDiagnosticsInput:
    """
    Best-effort loader for existing run outputs.

    The loader never recomputes pricing/accounting. It uses recorded path
    summaries, optional trajectory logs, optional ``residual_inputs.npz``, and
    optional sibling outer artifacts.
    """

    metadata: dict[str, Any] = {"run_dir": str(run_dir)}
    arrays = _load_optional_npz(run_dir / "residual_inputs.npz")
    path_results = _read_parquet_if_exists(run_dir / "path_results.parquet")
    exercise_summary = _read_parquet_if_exists(run_dir / "exercise_summary.parquet")
    trajectory = _read_parquet_if_exists(run_dir / "position_trajectory.parquet")
    if trajectory is None:
        trajectory = _read_parquet_if_exists(run_dir / "sparse_trajectory.parquet")

    outer_dir = _find_outer_artifacts_dir(run_dir)
    times = arrays.get("times")
    if times is None and outer_dir is not None and (outer_dir / "times.npy").exists():
        times = np.load(outer_dir / "times.npy")
    if times is None and trajectory is not None and "time" in trajectory.columns:
        times = np.asarray(sorted(trajectory["time"].unique()), dtype=np.float64)

    reference_values = arrays.get("reference_values", arrays.get("target_values"))
    semistatic_portfolio_values = arrays.get("semistatic_portfolio_values")
    semistatic_cash_values = arrays.get("semistatic_cash_values")
    if trajectory is not None:
        if reference_values is None and "target_mtm" in trajectory.columns:
            pivoted = _pivot_path_time(trajectory, "target_mtm")
            if np.isfinite(pivoted).any():
                reference_values = pivoted
        if semistatic_portfolio_values is None and "wealth_before_target_settlement" in trajectory.columns:
            semistatic_portfolio_values = _pivot_path_time(trajectory, "wealth_before_target_settlement")
        elif semistatic_portfolio_values is None and {"cash", "hedge_mtm"}.issubset(trajectory.columns):
            semistatic_portfolio_values = _pivot_path_time(trajectory, "cash") + _pivot_path_time(trajectory, "hedge_mtm")

    hedging_errors = arrays.get("hedging_errors")
    path_ids = None
    if path_results is not None:
        path_ids = path_results["path_id"].to_numpy(dtype=np.int64) if "path_id" in path_results.columns else None
        if hedging_errors is None and "hedging_error" in path_results.columns:
            hedging_errors = path_results["hedging_error"].to_numpy(dtype=np.float64)
        metadata["path_results_columns"] = list(path_results.columns)

    exercise_policy = _find_exercise_policy(run_dir)
    exercise_values = arrays.get("exercise_values")
    continuation_values = arrays.get("continuation_values")
    exercise_decisions = arrays.get("exercise_decisions")
    monitor_times = arrays.get("monitor_times")
    if exercise_policy is not None:
        metadata["exercise_policy_path"] = str(exercise_policy)
        policy = pd.read_parquet(exercise_policy)
        exercise_decision_column = "exercise" if "exercise" in policy.columns else "exercise_indicator"
        exercise_values = exercise_values if exercise_values is not None else _pivot_policy(policy, "exercise_value")
        continuation_values = continuation_values if continuation_values is not None else _pivot_policy(policy, "continuation_value")
        exercise_decisions = (
            exercise_decisions
            if exercise_decisions is not None
            else _pivot_policy(policy, exercise_decision_column).astype(bool)
        )
        monitor_times = monitor_times if monitor_times is not None else np.asarray(sorted(policy["time"].unique()), dtype=np.float64)
    elif exercise_summary is not None:
        metadata["exercise_summary_columns"] = list(exercise_summary.columns)

    curve_points = arrays.get("curve_points")
    swap_rates = arrays.get("swap_rates")
    swaption_prices = arrays.get("swaption_prices")
    swaption_vols = arrays.get("swaption_vols")
    if outer_dir is not None:
        metadata["outer_artifacts_dir"] = str(outer_dir)
        if curve_points is None and (outer_dir / "zero_rate_paths.npy").exists():
            curve_points = np.load(outer_dir / "zero_rate_paths.npy")
        if swap_rates is None and (outer_dir / "coterminal_swap_rate_paths.npy").exists():
            swap_rates = np.load(outer_dir / "coterminal_swap_rate_paths.npy")

    hedge_instrument_values = arrays.get("hedge_instrument_values")
    hedge_groups = _load_hedge_groups(run_dir, arrays, hedge_instrument_values)

    return ResidualDiagnosticsInput(
        times=times,
        reference_values=reference_values,
        semistatic_portfolio_values=semistatic_portfolio_values,
        semistatic_cash_values=semistatic_cash_values,
        hedging_errors=hedging_errors,
        exercise_values=exercise_values,
        continuation_values=continuation_values,
        exercise_decisions=exercise_decisions,
        exercise_times=None if exercise_summary is None or "exercise_time" not in exercise_summary else exercise_summary["exercise_time"].to_numpy(dtype=np.float64),
        monitor_times=monitor_times,
        swap_rates=swap_rates,
        curve_points=curve_points,
        swaption_prices=swaption_prices,
        swaption_vols=swaption_vols,
        hedge_instrument_values=hedge_instrument_values,
        hedge_instrument_groups=hedge_groups,
        training_state_values=arrays.get("training_state_values"),
        training_state_mean=arrays.get("training_state_mean"),
        training_state_cov=arrays.get("training_state_cov"),
        path_ids=path_ids,
        metadata=metadata,
    )


def _load_optional_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _read_parquet_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def _pivot_path_time(frame: pd.DataFrame, column: str) -> np.ndarray:
    pivot = frame.pivot(index="path_id", columns="time_idx", values=column).sort_index(axis=0).sort_index(axis=1)
    return pivot.to_numpy(dtype=np.float64)


def _pivot_policy(frame: pd.DataFrame, column: str) -> np.ndarray:
    pivot = frame.pivot(index="path_id", columns="time_idx", values=column).sort_index(axis=0).sort_index(axis=1)
    if frame[column].dtype == bool:
        return pivot.fillna(False).to_numpy(dtype=bool)
    return pivot.to_numpy(dtype=np.float64)


def _find_outer_artifacts_dir(run_dir: Path) -> Path | None:
    candidates = [
        run_dir / "outer_artifacts",
        run_dir.parent / "outer_artifacts",
        run_dir.parent.parent / "outer_artifacts",
    ]
    for candidate in candidates:
        if (candidate / "times.npy").exists():
            return candidate
    return None


def _find_exercise_policy(run_dir: Path) -> Path | None:
    candidates = [
        run_dir / "exercise_policy.parquet",
        run_dir / "exercise_boundary.parquet",
        run_dir / "shared_exercise_policy" / "exercise_policy.parquet",
        run_dir.parent / "shared_exercise_policy" / "exercise_policy.parquet",
        run_dir.parent.parent / "shared_exercise_policy" / "exercise_policy.parquet",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _load_hedge_groups(
    run_dir: Path,
    arrays: dict[str, np.ndarray],
    hedge_instrument_values: np.ndarray | None,
) -> dict[str, np.ndarray] | None:
    if hedge_instrument_values is None:
        return None
    explicit = arrays.get("hedge_instrument_group_codes")
    if explicit is not None:
        groups: dict[str, list[int]] = {}
        for idx, code in enumerate(explicit.astype(str).tolist()):
            groups.setdefault(code, []).append(idx)
        return {name: np.asarray(indices, dtype=np.int64) for name, indices in groups.items()}
    metadata_path = run_dir / "hedge_universe_metadata.parquet"
    if not metadata_path.exists():
        return {"combined": np.arange(hedge_instrument_values.shape[-1], dtype=np.int64)}
    meta = pd.read_parquet(metadata_path)
    if len(meta) != hedge_instrument_values.shape[-1]:
        return {"combined": np.arange(hedge_instrument_values.shape[-1], dtype=np.int64)}
    groups = {"combined": np.arange(len(meta), dtype=np.int64)}
    ids = meta["instrument_id"].astype(str) if "instrument_id" in meta.columns else pd.Series([""] * len(meta))
    source = meta["source"].astype(str) if "source" in meta.columns else pd.Series([""] * len(meta))
    groups["swaps"] = np.asarray([i for i, text in enumerate(ids) if "swap" in text and "swaption" not in text], dtype=np.int64)
    groups["swaptions"] = np.asarray([i for i, text in enumerate(ids) if "swaption" in text], dtype=np.int64)
    groups["semistatic_generated"] = np.asarray([i for i, text in enumerate(source) if text == "paper_semi_static"], dtype=np.int64)
    return {name: idx for name, idx in groups.items() if idx.size}


if __name__ == "__main__":
    main()
