from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rates_hedging.simulation.comparison import (  # noqa: E402
    run_inner_outer_model_comparison,
    run_strategy_comparison,
)
from rates_hedging.simulation.experiment import (  # noqa: E402
    build_hedge_instruments,
    build_inner_model,
    build_instrument,
    prepare_outer_artifacts,
)

DISPLAY_NAMES = {
    "no_hedge": "No hedge",
    "dynamic_delta": "Dynamic delta",
    "dynamic_delta_monthly": "Dynamic delta monthly",
    "dynamic_delta_vega": "Dynamic delta-vega",
    "semi_static": "Semi-static",
    "semi_static_boundary_weighted": "Boundary-weighted semi-static",
    "semi_static_residual_delta": "Semi-static + residual delta",
    "hw_inner_hw_outer": "HW inner / HW outer",
    "hw_inner_smbm_outer": "HW inner / SMBM outer",
    "high_vol_inner_smbm_outer": "High-vol HW inner / SMBM outer",
}

STRATEGY_CASES = (
    "no_hedge",
    "dynamic_delta",
    "dynamic_delta_monthly",
    "dynamic_delta_vega",
    "semi_static",
    "semi_static_boundary_weighted",
    "semi_static_residual_delta",
)
MISSPEC_CASES = ("hw_inner_hw_outer", "hw_inner_smbm_outer", "high_vol_inner_smbm_outer")

COLORS = {
    "No hedge": "#777777",
    "Dynamic delta": "#4c78a8",
    "Dynamic delta monthly": "#72b7b2",
    "Dynamic delta-vega": "#f58518",
    "Semi-static": "#2f8f5b",
    "Boundary-weighted semi-static": "#54a24b",
    "Semi-static + residual delta": "#b279a2",
    "HW inner / HW outer": "#2f8f5b",
    "HW inner / SMBM outer": "#d95f02",
    "High-vol HW inner / SMBM outer": "#7570b3",
}

POLICY_METADATA = {
    "no_hedge": ("unhedged", "none"),
    "dynamic_delta": ("dynamic", "quarterly"),
    "dynamic_delta_monthly": ("dynamic", "monthly"),
    "dynamic_delta_vega": ("dynamic", "quarterly"),
    "semi_static": ("semi_static", "event ladder"),
    "semi_static_boundary_weighted": ("semi_static", "event ladder"),
    "semi_static_residual_delta": ("overlay", "quarterly"),
}


@dataclass(frozen=True)
class ProfileDefaults:
    n_paths: int
    training_paths: int
    epochs: int
    seed_sweep: tuple[int, ...]


@dataclass(frozen=True)
class AssetPaths:
    asset_dir: Path
    figure_dir: Path
    source_dir: Path
    run_dir: Path


@dataclass(frozen=True)
class RunBundle:
    seed: int
    strategy_result: Any
    misspec_result: Any
    hw_artifacts: Any
    smbm_artifacts: Any


PROFILE_DEFAULTS = {
    "publication": ProfileDefaults(
        n_paths=8192,
        training_paths=5000,
        epochs=100,
        seed_sweep=(101, 202, 303, 404, 505),
    ),
    "quick": ProfileDefaults(
        n_paths=768,
        training_paths=800,
        epochs=35,
        seed_sweep=(606,),
    ),
}


def main() -> None:
    args = _parse_args()
    paths = _asset_paths(args.asset_dir)
    _prepare_directories(paths, keep_existing=args.keep_existing)

    bundles: list[RunBundle] = []
    for seed in args.seed_sweep:
        bundles.append(_run_seed(seed=seed, args=args, paths=paths))

    primary = bundles[0]
    strategy_paths = _tag_path_results(primary.strategy_result.path_results)
    misspec_paths = _tag_path_results(primary.misspec_result.path_results)
    strategy_metrics = _tail_metrics(strategy_paths, view="Strategy comparison", outer_model="SMBM")
    misspec_metrics = _tail_metrics(misspec_paths, view="Inner/outer comparison", outer_model=None)
    misspec_metrics["outer_model"] = misspec_metrics["case"].map(
        {
            "hw_inner_hw_outer": "HW 1F",
            "hw_inner_smbm_outer": "SMBM",
            "high_vol_inner_smbm_outer": "SMBM",
        }
    )

    tail_metrics = pd.concat([strategy_metrics, misspec_metrics], ignore_index=True)
    robustness = _robustness_metrics(bundles)
    calibration = _calibration_diagnostics(primary)
    semistatic_ladder = _semistatic_ladder_table(primary.strategy_result.runs["semi_static"])
    boundary_paths = _boundary_path_diagnostics(
        primary.misspec_result.path_results,
        primary.misspec_result.residual_diagnostics,
        preferred_case="hw_inner_smbm_outer",
    )
    hedge_policy_metrics = _hedge_policy_metrics(tail_metrics)
    model_risk_matrix = _model_risk_matrix(robustness)
    boundary_risk_summary = _boundary_risk_summary(
        primary.misspec_result.path_results,
        primary.misspec_result.residual_diagnostics,
        preferred_case="hw_inner_smbm_outer",
    )
    pnl_explain_summary, residual_hedgeability = _pnl_explain_tables(
        primary.strategy_result.runs["semi_static"],
        primary.smbm_artifacts,
    )
    case_study_summary = _case_study_summary(
        tail_metrics,
        model_risk_matrix,
        boundary_risk_summary,
    )

    _write_table(paths.asset_dir / "tail_metrics", tail_metrics, _tail_metric_columns())
    _write_table(paths.source_dir / "tail_metrics", tail_metrics, _tail_metric_columns())
    _write_table(paths.asset_dir / "robustness_metrics", robustness, list(robustness.columns))
    _write_table(paths.source_dir / "robustness_metrics", robustness, list(robustness.columns))
    _write_table(paths.asset_dir / "calibration_diagnostics", calibration, list(calibration.columns))
    _write_table(paths.source_dir / "calibration_diagnostics", calibration, list(calibration.columns))
    _write_table(paths.asset_dir / "semistatic_ladder", semistatic_ladder, list(semistatic_ladder.columns))
    _write_table(paths.source_dir / "semistatic_ladder", semistatic_ladder, list(semistatic_ladder.columns))
    _write_table(paths.asset_dir / "case_study_summary", case_study_summary, list(case_study_summary.columns))
    _write_table(paths.source_dir / "case_study_summary", case_study_summary, list(case_study_summary.columns))
    _write_table(paths.asset_dir / "hedge_policy_metrics", hedge_policy_metrics, list(hedge_policy_metrics.columns))
    _write_table(paths.source_dir / "hedge_policy_metrics", hedge_policy_metrics, list(hedge_policy_metrics.columns))
    _write_table(paths.asset_dir / "model_risk_matrix", model_risk_matrix, list(model_risk_matrix.columns))
    _write_table(paths.source_dir / "model_risk_matrix", model_risk_matrix, list(model_risk_matrix.columns))
    _write_table(paths.asset_dir / "pnl_explain_summary", pnl_explain_summary, list(pnl_explain_summary.columns))
    _write_table(paths.source_dir / "pnl_explain_summary", pnl_explain_summary, list(pnl_explain_summary.columns))
    _write_table(paths.asset_dir / "boundary_risk_summary", boundary_risk_summary, list(boundary_risk_summary.columns))
    _write_table(paths.source_dir / "boundary_risk_summary", boundary_risk_summary, list(boundary_risk_summary.columns))
    _write_table(paths.asset_dir / "residual_hedgeability", residual_hedgeability, list(residual_hedgeability.columns))
    _write_table(paths.source_dir / "residual_hedgeability", residual_hedgeability, list(residual_hedgeability.columns))
    boundary_paths.to_csv(paths.asset_dir / "boundary_path_diagnostics.csv", index=False)
    boundary_paths.to_csv(paths.source_dir / "boundary_path_diagnostics.csv", index=False)
    strategy_paths.to_csv(paths.source_dir / "strategy_path_results.csv", index=False)
    misspec_paths.to_csv(paths.source_dir / "misspecification_path_results.csv", index=False)

    _plot_loss_distribution(strategy_paths, tail_metrics, paths.figure_dir / "loss_distribution")
    _plot_strategy_tail_comparison(
        tail_metrics[tail_metrics["view"] == "Strategy comparison"],
        paths.figure_dir / "strategy_tail_comparison",
    )
    _plot_misspecification_seed_robustness(robustness, paths.figure_dir / "misspecification_seed_robustness")
    _plot_exercise_boundary_scatter(boundary_paths, paths.figure_dir / "exercise_boundary_scatter")
    _plot_semistatic_ladder_training(
        semistatic_ladder,
        primary.strategy_result.runs["semi_static"].training_diagnostics,
        paths.figure_dir / "semistatic_ladder_training",
    )
    _plot_tail_frontier(hedge_policy_metrics, paths.figure_dir / "tail_frontier")
    _plot_model_risk_heatmap(model_risk_matrix, paths.figure_dir / "model_risk_heatmap")
    _plot_pnl_explain_summary(pnl_explain_summary, paths.figure_dir / "pnl_explain_summary")
    _plot_boundary_risk_summary(boundary_risk_summary, paths.figure_dir / "boundary_risk_summary")

    _write_mini_writeup(paths, args, tail_metrics, robustness, boundary_paths, case_study_summary)
    _write_readme_section(paths, tail_metrics, case_study_summary)
    _write_manifest(
        paths,
        args,
        tail_metrics,
        robustness,
        calibration,
        semistatic_ladder,
        boundary_paths,
        case_study_summary,
        hedge_policy_metrics,
        model_risk_matrix,
        pnl_explain_summary,
        boundary_risk_summary,
        residual_hedgeability,
    )

    if not args.keep_runs:
        shutil.rmtree(paths.run_dir)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate README-ready Bermudan hedging evidence assets.")
    parser.add_argument("--profile", choices=tuple(PROFILE_DEFAULTS), default="publication")
    parser.add_argument("--n-paths", default=None, help="Path count, or 'small' for a smoke-test size.")
    parser.add_argument("--training-paths", default=None, help="Training path count, or 'small' for a smoke-test size.")
    parser.add_argument("--epochs", default=None, help="Training epochs, or 'small' for a smoke-test size.")
    parser.add_argument("--seed-sweep", default=None, help="Comma-separated seed list. Overrides profile seeds.")
    parser.add_argument("--asset-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--keep-existing", action="store_true", help="Reuse this script's own fresh_runs directory.")
    parser.add_argument("--keep-runs", action="store_true", help="Keep raw fresh run outputs after compact assets are written.")
    args = parser.parse_args()

    defaults = PROFILE_DEFAULTS[args.profile]
    args.n_paths = _parse_int_or_small(args.n_paths, default=defaults.n_paths, small=64)
    args.training_paths = _parse_int_or_small(args.training_paths, default=defaults.training_paths, small=96)
    args.epochs = _parse_int_or_small(args.epochs, default=defaults.epochs, small=2)
    if args.seed_sweep is None:
        args.seed_sweep = defaults.seed_sweep
    else:
        args.seed_sweep = tuple(int(seed.strip()) for seed in args.seed_sweep.split(",") if seed.strip())
    if not args.seed_sweep:
        raise ValueError("At least one seed must be supplied.")
    return args


def _parse_int_or_small(value: str | None, *, default: int, small: int) -> int:
    if value is None:
        return int(default)
    if str(value).strip().lower() == "small":
        return int(small)
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("Numeric README asset overrides must be positive.")
    return parsed


def _asset_paths(asset_dir: Path) -> AssetPaths:
    asset_dir = asset_dir.resolve()
    return AssetPaths(
        asset_dir=asset_dir,
        figure_dir=asset_dir / "figures",
        source_dir=asset_dir / "source_data",
        run_dir=asset_dir / "fresh_runs",
    )


def _prepare_directories(paths: AssetPaths, *, keep_existing: bool) -> None:
    paths.asset_dir.mkdir(parents=True, exist_ok=True)
    for directory in (paths.figure_dir, paths.source_dir):
        if directory.exists() and not keep_existing:
            resolved = directory.resolve()
            if paths.asset_dir not in resolved.parents:
                raise RuntimeError(f"Refusing to delete directory outside asset tree: {resolved}")
            shutil.rmtree(resolved)
        directory.mkdir(parents=True, exist_ok=True)
    if paths.run_dir.exists() and not keep_existing:
        resolved = paths.run_dir.resolve()
        if paths.asset_dir not in resolved.parents:
            raise RuntimeError(f"Refusing to delete run directory outside asset tree: {resolved}")
        shutil.rmtree(resolved)
    paths.run_dir.mkdir(parents=True, exist_ok=True)


def _run_seed(*, seed: int, args: argparse.Namespace, paths: AssetPaths) -> RunBundle:
    config = _base_config(args, seed=seed)
    target = build_instrument(config["target"])
    hedge_instruments = build_hedge_instruments(config)
    inner_model = build_inner_model(config["inner_model"])

    seed_dir = paths.run_dir / f"seed_{seed}"
    hw_artifacts = prepare_outer_artifacts(
        outer_model_config=config["outer_model"],
        artifact_dir=seed_dir / "outer_hw",
        mode="load_or_generate" if args.keep_existing else "regenerate",
    )
    smbm_config = _smbm_outer_config(args, seed=seed)
    smbm_artifacts = prepare_outer_artifacts(
        outer_model_config=smbm_config,
        artifact_dir=seed_dir / "outer_smbm",
        mode="load_or_generate" if args.keep_existing else "regenerate",
    )

    strategy_config = {**config, "outer_model": smbm_config}
    strategy_result = run_strategy_comparison(
        target=target,
        hedge_instruments=hedge_instruments,
        inner_model=inner_model,
        outer_artifacts=smbm_artifacts,
        base_config=strategy_config,
        strategy_configs=_strategy_configs(config),
        output_dir=seed_dir / "strategy_comparison",
    )

    inner_model_configs = {
        "hw_base": config["inner_model"],
        "hw_high_vol": {**config["inner_model"], "volatility": 0.015},
    }
    misspec_base_config = {**config, "strategy": _semi_static_strategy_config(config)}
    misspec_result = run_inner_outer_model_comparison(
        target=target,
        hedge_instruments=[],
        outer_artifacts_by_case={"hw_outer": hw_artifacts, "smbm_outer": smbm_artifacts},
        inner_model_configs=inner_model_configs,
        cases={
            "hw_inner_hw_outer": {"inner_model": "hw_base", "outer_artifacts": "hw_outer"},
            "hw_inner_smbm_outer": {"inner_model": "hw_base", "outer_artifacts": "smbm_outer"},
            "high_vol_inner_smbm_outer": {"inner_model": "hw_high_vol", "outer_artifacts": "smbm_outer"},
        },
        base_config=misspec_base_config,
        output_dir=seed_dir / "misspecification",
    )
    return RunBundle(
        seed=seed,
        strategy_result=strategy_result,
        misspec_result=misspec_result,
        hw_artifacts=hw_artifacts,
        smbm_artifacts=smbm_artifacts,
    )


def _base_config(args: argparse.Namespace, *, seed: int) -> dict[str, Any]:
    curve_nodes = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0]
    initial_rates = [0.03] * len(curve_nodes)
    return {
        "outer_model": {
            "name": "hull_white_1f",
            "scenario_id": f"readme_hw1f_seed_{seed}",
            "n_paths": int(args.n_paths),
            "seed": int(seed),
            "times": {"start": 0.0, "end": 5.0, "dt": 0.25},
            "curve_node_times": curve_nodes,
            "initial_zero_rates": initial_rates,
            "measure": "physical",
            "mean_reversion": 0.01,
            "volatility": 0.01,
            "physical_drift": {"long_run_factor_mean": 0.0, "market_price_of_risk": 0.0},
            "calibration": {"fit_volatility": False, "volatility_method": "configured"},
        },
        "inner_model": {
            "name": "hull_white_1f",
            "mean_reversion": 0.01,
            "volatility": 0.01,
            "initial_curve_node_times": curve_nodes,
            "initial_zero_rates": initial_rates,
            "pricing_priority": ["analytical", "tree", "monte_carlo"],
            "allow_monte_carlo_fallback": False,
            "tree": {"substeps_between_events": 1, "max_nodes_per_time": 121},
            "bumping": {
                "rate_shocks": {
                    "parallel": {"size": 1.0e-4},
                    "key_rate": {"nodes": [], "size": 1.0e-4},
                }
            },
        },
        "target": _target_config(),
        "hedge_instruments": _overlay_swap_configs(),
        "accounting": {
            "target_position": "short",
            "transaction_cost": {"type": "proportional", "rate": 0.0},
            "logging_level": 2,
        },
        "outputs": {"save_plots": False},
        "semi_static_training": _training_config(args, seed=seed),
    }


def _target_config() -> dict[str, Any]:
    return {
        "type": "bermudan_swaption",
        "instrument_id": "readme_receiver_bermudan",
        "exercise_times": [1.0, 2.0, 3.0, 4.0],
        "option_type": "receiver",
        "underlying_swap": {
            "type": "vanilla_swap",
            "instrument_id": "readme_underlying_swap",
            "effective_time": 1.0,
            "maturity_time": 5.0,
            "fixed_rate": 0.03045453395351685,
            "notional": 100_000_000.0,
            "payment_frequency": 1.0,
            "payer": False,
        },
    }


def _overlay_swap_configs() -> list[dict[str, Any]]:
    return [
        {
            "type": "vanilla_swap",
            "instrument_id": f"coterminal_receiver_swap_{int(effective)}y_5y",
            "effective_time": float(effective),
            "maturity_time": 5.0,
            "fixed_rate": 0.03045453395351685,
            "notional": 100_000_000.0,
            "payment_frequency": 1.0,
            "payer": False,
        }
        for effective in (1.0, 2.0, 3.0, 4.0)
    ]


def _training_config(args: argparse.Namespace, *, seed: int) -> dict[str, Any]:
    return {
        "hidden_nodes": 16,
        "training_paths": int(args.training_paths),
        "seed": int(seed) + 17,
        "learning_rate": 2.0e-4,
        "batch_size": 64,
        "n_epochs": int(args.epochs),
        "hedge_bond_maturities": [5.0],
        "validation_fraction": 0.2,
    }


def _smbm_outer_config(args: argparse.Namespace, *, seed: int) -> dict[str, Any]:
    return {
        "name": "swap_market_bergomi",
        "scenario_id": f"readme_smbm_high_vol_seed_{seed}",
        "n_paths": int(args.n_paths),
        "seed": int(seed),
        "times": {"start": 0.0, "end": 5.0, "dt": 0.25},
        "curve_node_times": [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0],
        "initial_zero_rates": [0.03] * 8,
        "measure": "physical",
        "coterminal_expiries": [1.0, 2.0, 3.0, 4.0],
        "terminal_maturity": 5.0,
        "payment_frequency": 1.0,
        "initial_variances": [0.000225, 0.000225, 0.000225, 0.000225],
        "vol_of_vol": [0.8, 0.8, 0.8, 0.8],
        "variance_mean_reversion": [1.0, 1.0, 1.0, 1.0],
        "rate_vol_scales": [2.0, 2.0, 2.0, 2.0],
        "rate_correlation_decay": 4.0,
        "variance_correlation_decay": 4.0,
        "rate_variance_correlation": -0.4,
        "variance_floor": 1.0e-10,
        "physical_drift": {
            "rate_mean_reversion": [0.0, 0.0, 0.0, 0.0],
            "long_run_swap_rates": None,
            "swap_rate_drift": [0.0, 0.0, 0.0, 0.0],
            "variance_factor_drift": [0.0, 0.0, 0.0, 0.0],
        },
        "calibration": {"fit_initial_variances": False, "initial_variance_method": "configured"},
        "apply_rate_bounds": False,
        "curve_adapter": {"method": "positive_discount_fit", "smoothness_weight": 0.0, "fail_on_basis_above": None},
        "swaption_cube": {"type": "constant_normal", "normal_vol": 0.01},
    }


def _strategy_configs(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    training = dict(config["semi_static_training"])
    return {
        "no_hedge": {
            "name": "no_hedge",
            "rebalance_frequency": "every_time",
            "retrain_times": [],
        },
        "dynamic_delta": {
            "name": "parallel_delta_hedge",
            "rebalance_frequency": "quarterly",
            "retrain_times": [],
            "bump": {"type": "parallel_zero_rate", "size": 1.0e-4},
        },
        "dynamic_delta_monthly": {
            "name": "parallel_delta_hedge",
            "rebalance_frequency": "monthly",
            "retrain_times": [],
            "bump": {"type": "parallel_zero_rate", "size": 1.0e-4},
        },
        "dynamic_delta_vega": {
            "name": "dynamic_delta_vega_hedge",
            "rebalance_frequency": "quarterly",
            "retrain_times": [],
            "ridge": 1.0e-12,
        },
        "semi_static": _semi_static_strategy_config(config),
        "semi_static_boundary_weighted": _boundary_weighted_strategy_config(config),
        "semi_static_residual_delta": {
            "name": "paper_semi_static_residual_delta",
            "rebalance_frequency": "quarterly",
            "retrain_times": [],
            "ridge": 1.0e-8,
            "bump": {"type": "parallel_zero_rate", "size": 1.0e-4},
            "training": training,
        },
    }


def _semi_static_strategy_config(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "paper_semi_static_bond_option",
        "rebalance_frequency": "every_time",
        "retrain_times": [],
        "training": dict(config["semi_static_training"]),
    }


def _boundary_weighted_strategy_config(config: dict[str, Any]) -> dict[str, Any]:
    training = dict(config["semi_static_training"])
    training["boundary_weighting"] = {
        "enabled": True,
        "lambda_boundary": 5.0,
        "eta_boundary": 1_000_000.0,
        "max_weight": 20.0,
        "normalize": True,
    }
    return {
        "name": "paper_semi_static_bond_option",
        "rebalance_frequency": "every_time",
        "retrain_times": [],
        "training": training,
    }


def _tag_path_results(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None:
        return pd.DataFrame()
    tagged = frame.copy()
    tagged["label"] = tagged["case"].map(DISPLAY_NAMES).fillna(tagged["case"].astype(str))
    return tagged[tagged["case"].isin((*STRATEGY_CASES, *MISSPEC_CASES))].copy()


def _tail_metrics(paths: pd.DataFrame, *, view: str, outer_model: str | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for case, group in paths.groupby("case", sort=False):
        loss = group["loss"].to_numpy(dtype=np.float64)
        hedge_error = group["hedging_error"].to_numpy(dtype=np.float64)
        row = {
            "view": view,
            "case": case,
            "label": DISPLAY_NAMES.get(case, case),
            "outer_model": outer_model if outer_model is not None else "mixed",
            "inner_model": _inner_model_label(case),
            "n_paths": int(loss.size),
            "mean_loss_mm": float(np.mean(loss) / 1.0e6),
            "std_loss_mm": float(np.std(loss, ddof=1) / 1.0e6) if loss.size > 1 else 0.0,
            "var95_loss_mm": float(np.quantile(loss, 0.95) / 1.0e6),
            "es95_loss_mm": _expected_shortfall(loss, 0.95) / 1.0e6,
            "es99_loss_mm": _expected_shortfall(loss, 0.99) / 1.0e6,
            "rmse_mm": float(np.sqrt(np.mean(hedge_error * hedge_error)) / 1.0e6),
            "mae_mm": float(np.mean(np.abs(hedge_error)) / 1.0e6),
            "mean_hedging_error_mm": float(np.mean(hedge_error) / 1.0e6),
            "exercise_rate_pct": float(100.0 * group["exercised"].mean()) if "exercised" in group else np.nan,
            "mean_rebalances": float(group["n_rebalances"].mean()) if "n_rebalances" in group else np.nan,
            "mean_transaction_cost_mm": (
                float(group["total_transaction_costs"].mean() / 1.0e6)
                if "total_transaction_costs" in group
                else np.nan
            ),
        }
        if case == "hw_inner_hw_outer":
            row["outer_model"] = "HW 1F"
        elif case in {"hw_inner_smbm_outer", "high_vol_inner_smbm_outer"}:
            row["outer_model"] = "SMBM"
        rows.append(row)
    return pd.DataFrame(rows)


def _inner_model_label(case: str) -> str:
    if case == "high_vol_inner_smbm_outer":
        return "High-vol HW 1F"
    return "HW 1F"


def _robustness_metrics(bundles: list[RunBundle]) -> pd.DataFrame:
    frames = []
    for bundle in bundles:
        strategy = _tail_metrics(_tag_path_results(bundle.strategy_result.path_results), view="Strategy comparison", outer_model="SMBM")
        misspec = _tail_metrics(_tag_path_results(bundle.misspec_result.path_results), view="Inner/outer comparison", outer_model=None)
        frame = pd.concat([strategy, misspec], ignore_index=True)
        frame["seed"] = bundle.seed
        frames.append(frame)
    columns = [
        "seed",
        "view",
        "case",
        "label",
        "outer_model",
        "inner_model",
        "n_paths",
        "es95_loss_mm",
        "es99_loss_mm",
        "rmse_mm",
        "mae_mm",
        "exercise_rate_pct",
        "mean_rebalances",
    ]
    return pd.concat(frames, ignore_index=True)[columns]


def _calibration_diagnostics(bundle: RunBundle) -> pd.DataFrame:
    rows = []
    for label, artifacts in (("HW 1F outer", bundle.hw_artifacts), ("SMBM outer", bundle.smbm_artifacts)):
        params = artifacts.model_params or {}
        metadata = artifacts.metadata or {}
        row = {
            "model": label,
            "measure": params.get("measure", metadata.get("measure", "")),
            "curve_nodes": len(artifacts.curve_node_times),
            "initial_zero_rate_min_pct": float(np.min(artifacts.zero_rate_paths[:, 0, :]) * 100.0),
            "initial_zero_rate_max_pct": float(np.max(artifacts.zero_rate_paths[:, 0, :]) * 100.0),
            "swaption_surface": _cube_label(artifacts.swaption_cube),
            "physical_drift": json.dumps(params.get("physical_drift", {}), sort_keys=True),
            "calibration": json.dumps(params.get("calibration", {}), sort_keys=True),
        }
        if label.startswith("HW"):
            row["volatility"] = params.get("volatility", params.get("calibration", {}).get("volatility"))
            row["adapter_basis_max_bp"] = np.nan
        else:
            adapter = params.get("adapter_diagnostics", {})
            row["volatility"] = json.dumps(params.get("initial_variances", []))
            row["adapter_basis_max_bp"] = float(adapter.get("max_abs_coterminal_rate_basis", np.nan) * 1.0e4)
        rows.append(row)
    return pd.DataFrame(rows)


def _cube_label(cube: Any) -> str:
    if cube is None:
        return "none"
    if hasattr(cube, "normal_vol"):
        return f"constant normal {float(cube.normal_vol) * 1.0e4:.0f} bp"
    if hasattr(cube, "normal_vols"):
        vols = np.asarray(cube.normal_vols, dtype=np.float64)
        return f"grid normal {vols.min() * 1.0e4:.0f}-{vols.max() * 1.0e4:.0f} bp"
    return type(cube).__name__


def _semistatic_ladder_table(run: Any) -> pd.DataFrame:
    ladder = pd.DataFrame() if run.portfolio_ladder is None else run.portfolio_ladder.copy()
    if ladder.empty:
        return ladder
    ladder["quantity_abs"] = ladder["quantity"].abs()
    ladder["notional_equivalent_mm"] = ladder["quantity_abs"] / 1.0e6
    ladder["instrument_family"] = ladder["term_type"].astype(str)
    return ladder[
        [
            "step_index",
            "start_time",
            "exercise_time",
            "instrument_family",
            "quantity",
            "notional_equivalent_mm",
            "maturity",
            "expiry",
            "strike",
        ]
    ].copy()


def _boundary_path_diagnostics(
    path_results: pd.DataFrame | None,
    residual: pd.DataFrame | None,
    *,
    preferred_case: str,
) -> pd.DataFrame:
    if path_results is None or residual is None or residual.empty:
        return pd.DataFrame()
    paths = path_results[path_results["case"] == preferred_case].copy()
    boundary = residual[
        (residual["case"] == preferred_case)
        & (residual["diagnostic_type"] == "exercise_boundary")
        & (residual["active"].astype(bool))
        & np.isfinite(residual["boundary_distance"])
    ].copy()
    if paths.empty or boundary.empty:
        return pd.DataFrame()
    boundary["abs_boundary_distance"] = boundary["boundary_distance"].abs()
    agg = (
        boundary.groupby("path_id", as_index=False)
        .agg(
            min_abs_boundary_distance=("abs_boundary_distance", "min"),
            mean_abs_boundary_distance=("abs_boundary_distance", "mean"),
            closest_monitor_time=("diagnostic_time", "first"),
            monitor_rows=("path_id", "size"),
        )
        .copy()
    )
    tail_cut = float(paths["loss"].quantile(0.95))
    paths = paths[["path_id", "loss", "hedging_error", "exercised", "exercise_time", "case"]].copy()
    paths["tail_loss_es95_member"] = paths["loss"] >= tail_cut
    merged = paths.merge(agg, on="path_id", how="left")
    merged["loss_mm"] = merged["loss"] / 1.0e6
    merged["min_abs_boundary_distance_mm"] = merged["min_abs_boundary_distance"] / 1.0e6
    merged["mean_abs_boundary_distance_mm"] = merged["mean_abs_boundary_distance"] / 1.0e6
    return merged


def _hedge_policy_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    frame = metrics[metrics["view"] == "Strategy comparison"].copy()
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "policy",
                "label",
                "category",
                "rebalance_frequency",
                "n_paths",
                "es95_loss_mm",
                "es99_loss_mm",
                "rmse_mm",
                "mae_mm",
                "mean_rebalances",
                "mean_transaction_cost_mm",
                "overlay_check",
            ]
        )
    frame["policy"] = frame["case"]
    frame["category"] = frame["case"].map(lambda case: POLICY_METADATA.get(case, ("other", "unknown"))[0])
    frame["rebalance_frequency"] = frame["case"].map(lambda case: POLICY_METADATA.get(case, ("other", "unknown"))[1])
    semi_es95 = _maybe_metric(frame, "semi_static", "es95_loss_mm")
    frame["overlay_check"] = ""
    if np.isfinite(semi_es95):
        residual_mask = frame["case"] == "semi_static_residual_delta"
        frame.loc[residual_mask, "overlay_check"] = np.where(
            frame.loc[residual_mask, "es95_loss_mm"] <= semi_es95,
            "improved ES95 versus semi-static",
            "worse ES95 versus semi-static",
        )
    columns = [
        "policy",
        "label",
        "category",
        "rebalance_frequency",
        "n_paths",
        "es95_loss_mm",
        "es99_loss_mm",
        "rmse_mm",
        "mae_mm",
        "exercise_rate_pct",
        "mean_rebalances",
        "mean_transaction_cost_mm",
        "overlay_check",
    ]
    return frame[columns].copy()


def _model_risk_matrix(robustness: pd.DataFrame) -> pd.DataFrame:
    frame = robustness[robustness["view"] == "Inner/outer comparison"].copy()
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "case",
                "label",
                "inner_model",
                "outer_model",
                "n_seeds",
                "median_es95_loss_mm",
                "p10_es95_loss_mm",
                "p90_es95_loss_mm",
                "median_rmse_mm",
            ]
        )
    rows = []
    for case, group in frame.groupby("case", sort=False):
        es95 = group["es95_loss_mm"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "case": case,
                "label": DISPLAY_NAMES.get(case, case),
                "inner_model": _inner_model_label(case),
                "outer_model": "HW 1F" if case == "hw_inner_hw_outer" else "SMBM",
                "n_seeds": int(es95.size),
                "median_es95_loss_mm": float(np.median(es95)),
                "p10_es95_loss_mm": float(np.quantile(es95, 0.1)),
                "p90_es95_loss_mm": float(np.quantile(es95, 0.9)),
                "median_rmse_mm": float(group["rmse_mm"].median()),
            }
        )
    return pd.DataFrame(rows)


def _boundary_risk_summary(
    path_results: pd.DataFrame | None,
    residual: pd.DataFrame | None,
    *,
    preferred_case: str,
) -> pd.DataFrame:
    if path_results is None or residual is None or residual.empty:
        return _empty_boundary_risk_summary()
    paths = path_results[path_results["case"] == preferred_case][["path_id", "loss"]].copy()
    boundary = residual[
        (residual["case"] == preferred_case)
        & (residual["diagnostic_type"] == "exercise_boundary")
        & (residual["active"].astype(bool))
        & np.isfinite(residual["boundary_distance"])
    ].copy()
    if paths.empty or boundary.empty:
        return _empty_boundary_risk_summary()
    boundary = boundary.merge(paths, on="path_id", how="left", suffixes=("", "_terminal"))
    boundary["abs_boundary_distance"] = boundary["boundary_distance"].abs()
    boundary["boundary_bucket"] = _distance_buckets(boundary["abs_boundary_distance"])
    tail_cut = float(paths["loss"].quantile(0.95))
    boundary["tail_member"] = boundary["loss"] >= tail_cut
    rows = []
    group_cols = ["diagnostic_time", "exercise_region_label", "boundary_bucket"]
    for keys, group in boundary.groupby(group_cols, dropna=False, sort=True):
        exercise_time, region, bucket = keys
        loss = group["loss"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "exercise_time": float(exercise_time),
                "exercise_region_label": str(region),
                "boundary_bucket": str(bucket),
                "path_count": int(loss.size),
                "mean_loss_mm": float(np.mean(loss) / 1.0e6),
                "es95_loss_mm": _expected_shortfall(loss, 0.95) / 1.0e6,
                "tail_member_rate_pct": float(100.0 * group["tail_member"].mean()),
                "mean_abs_boundary_distance_mm": float(group["abs_boundary_distance"].mean() / 1.0e6),
            }
        )
    return pd.DataFrame(rows)


def _empty_boundary_risk_summary() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "exercise_time",
            "exercise_region_label",
            "boundary_bucket",
            "path_count",
            "mean_loss_mm",
            "es95_loss_mm",
            "tail_member_rate_pct",
            "mean_abs_boundary_distance_mm",
        ]
    )


def _distance_buckets(values: pd.Series) -> pd.Series:
    labels = ["close", "middle", "far"]
    finite = np.isfinite(values.to_numpy(dtype=np.float64))
    buckets = pd.Series(np.full(values.shape[0], "unknown", dtype=object), index=values.index)
    if finite.sum() < 3:
        buckets.loc[finite] = "close"
        return buckets
    ranks = values[finite].rank(method="first")
    buckets.loc[finite] = pd.qcut(ranks, q=3, labels=labels, duplicates="drop").astype(str)
    return buckets


def _pnl_explain_tables(run: Any, artifacts: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    intervals = _interval_pnl_frame(run, artifacts)
    if intervals.empty:
        empty_summary = pd.DataFrame(
            columns=[
                "component",
                "interval_kind",
                "bucket_name",
                "n_observations",
                "rmse_held_pnl_mm",
                "rmse_explained_pnl_mm",
                "rmse_residual_pnl_mm",
                "mean_explained_pnl_mm",
                "mean_abs_bucket_pnl_mm",
                "variance_reduction_pct",
            ]
        )
        empty_hedgeability = pd.DataFrame(
            columns=[
                "factor_set",
                "n_observations",
                "variance_reduction_pct",
                "condition_number",
                "effective_rank",
            ]
        )
        return empty_summary, empty_hedgeability

    factors = ["level_move", "slope_move", "curvature_move"]
    x = intervals[factors].to_numpy(dtype=np.float64)
    y = intervals["held_interval_pnl"].to_numpy(dtype=np.float64)
    x_mean = x.mean(axis=0, keepdims=True)
    y_mean = float(y.mean())
    beta = _ridge_beta(x, y, ridge=1.0e-12)
    intervals["explained_pnl"] = (x - x_mean) @ beta + y_mean
    intervals["residual_pnl"] = y - intervals["explained_pnl"]
    for idx, factor in enumerate(factors):
        intervals[f"{factor}_pnl"] = (x[:, idx] - x_mean[0, idx]) * beta[idx]

    rows = []
    for interval_kind, group in intervals.groupby("interval_kind", sort=False):
        held = group["held_interval_pnl"].to_numpy(dtype=np.float64)
        explained = group["explained_pnl"].to_numpy(dtype=np.float64)
        residual = group["residual_pnl"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "component": "total",
                "interval_kind": interval_kind,
                "bucket_name": "all_rate_factors",
                "n_observations": int(group.shape[0]),
                "rmse_held_pnl_mm": _rmse(held) / 1.0e6,
                "rmse_explained_pnl_mm": _rmse(explained) / 1.0e6,
                "rmse_residual_pnl_mm": _rmse(residual) / 1.0e6,
                "mean_explained_pnl_mm": float(np.mean(explained) / 1.0e6),
                "mean_abs_bucket_pnl_mm": float(np.mean(np.abs(explained)) / 1.0e6),
                "variance_reduction_pct": _variance_reduction(held, residual),
            }
        )
    for factor in factors:
        bucket_pnl = intervals[f"{factor}_pnl"].to_numpy(dtype=np.float64)
        rows.append(
            {
                "component": "rate_bucket",
                "interval_kind": "all",
                "bucket_name": factor.replace("_move", ""),
                "n_observations": int(intervals.shape[0]),
                "rmse_held_pnl_mm": _rmse(y) / 1.0e6,
                "rmse_explained_pnl_mm": _rmse(bucket_pnl) / 1.0e6,
                "rmse_residual_pnl_mm": _rmse(y - bucket_pnl) / 1.0e6,
                "mean_explained_pnl_mm": float(np.mean(bucket_pnl) / 1.0e6),
                "mean_abs_bucket_pnl_mm": float(np.mean(np.abs(bucket_pnl)) / 1.0e6),
                "variance_reduction_pct": _variance_reduction(y, y - bucket_pnl),
            }
        )
    hedgeability = _residual_hedgeability(intervals, factors)
    return pd.DataFrame(rows), hedgeability


def _interval_pnl_frame(run: Any, artifacts: Any) -> pd.DataFrame:
    positions = run.position_trajectory
    sparse = run.sparse_trajectory
    if positions is None or sparse is None or positions.empty or sparse.empty:
        return pd.DataFrame()
    start = positions[["path_id", "time_idx", "time", "wealth_after_target_settlement"]].copy()
    start = start.rename(
        columns={
            "time_idx": "start_time_idx",
            "time": "start_time",
            "wealth_after_target_settlement": "start_wealth_after_target_settlement",
        }
    )
    end = sparse[["path_id", "time_idx", "time", "wealth_before_target_settlement"]].copy()
    end = end.rename(
        columns={
            "time_idx": "end_time_idx",
            "time": "end_time",
            "wealth_before_target_settlement": "end_wealth_before_target_settlement",
        }
    )
    frame = start.merge(end, on="path_id", how="inner")
    frame = frame[frame["end_time_idx"] == frame["start_time_idx"] + 1].copy()
    if frame.empty:
        return frame
    frame["held_interval_pnl"] = (
        frame["end_wealth_before_target_settlement"] - frame["start_wealth_after_target_settlement"]
    )
    node_times = np.asarray(artifacts.curve_node_times, dtype=np.float64)
    weights_level = np.ones_like(node_times) / node_times.size
    centered = node_times - float(node_times.mean())
    weights_slope = centered / max(float(np.sum(centered * centered)), 1.0e-12)
    curvature_raw = centered * centered - float(np.mean(centered * centered))
    weights_curvature = curvature_raw / max(float(np.sum(curvature_raw * curvature_raw)), 1.0e-12)
    start_idx = frame["start_time_idx"].to_numpy(dtype=np.int64)
    end_idx = frame["end_time_idx"].to_numpy(dtype=np.int64)
    path_idx = frame["path_id"].to_numpy(dtype=np.int64)
    dz = artifacts.zero_rate_paths[path_idx, end_idx, :] - artifacts.zero_rate_paths[path_idx, start_idx, :]
    frame["level_move"] = dz @ weights_level
    frame["slope_move"] = dz @ weights_slope
    frame["curvature_move"] = dz @ weights_curvature
    exercise_times = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    near_exercise = np.isclose(frame["end_time"].to_numpy(dtype=np.float64)[:, None], exercise_times[None, :]).any(axis=1)
    frame["interval_kind"] = np.where(near_exercise, "exercise_date", "between_exercise_dates")
    return frame[
        [
            "path_id",
            "start_time_idx",
            "end_time_idx",
            "start_time",
            "end_time",
            "interval_kind",
            "held_interval_pnl",
            "level_move",
            "slope_move",
            "curvature_move",
        ]
    ].copy()


def _ridge_beta(x: np.ndarray, y: np.ndarray, *, ridge: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_centered = x - x.mean(axis=0, keepdims=True)
    y_centered = y - y.mean()
    lhs = x_centered.T @ x_centered + float(ridge) * np.eye(x_centered.shape[1])
    rhs = x_centered.T @ y_centered
    return np.linalg.pinv(lhs) @ rhs


def _residual_hedgeability(intervals: pd.DataFrame, factors: list[str]) -> pd.DataFrame:
    y = intervals["held_interval_pnl"].to_numpy(dtype=np.float64)
    x_all = intervals[factors].to_numpy(dtype=np.float64)
    rows = [_hedgeability_row("level_slope_curvature", x_all, y)]
    for factor in factors:
        rows.append(_hedgeability_row(factor.replace("_move", ""), intervals[[factor]].to_numpy(dtype=np.float64), y))
    return pd.DataFrame(rows)


def _hedgeability_row(name: str, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    n = int(y.size)
    if n < 4:
        return {
            "factor_set": name,
            "n_observations": n,
            "variance_reduction_pct": np.nan,
            "condition_number": np.nan,
            "effective_rank": np.nan,
        }
    order = np.arange(n)
    train = order[order % 2 == 0]
    test = order[order % 2 == 1]
    beta = _ridge_beta(x[train], y[train], ridge=1.0e-12)
    fitted = (x[test] - x[train].mean(axis=0, keepdims=True)) @ beta + float(y[train].mean())
    residual = y[test] - fitted
    sv = np.linalg.svd(x[train] - x[train].mean(axis=0, keepdims=True), compute_uv=False)
    total = float(np.sum(sv))
    entropy = -np.sum((sv / total) * np.log(np.maximum(sv / total, 1.0e-16))) if total > 0.0 else np.nan
    return {
        "factor_set": name,
        "n_observations": n,
        "variance_reduction_pct": _variance_reduction(y[test], residual),
        "condition_number": float(np.linalg.cond(x[train])) if x[train].size else np.nan,
        "effective_rank": float(np.exp(entropy)) if np.isfinite(entropy) else np.nan,
    }


def _case_study_summary(
    metrics: pd.DataFrame,
    model_risk: pd.DataFrame,
    boundary_risk: pd.DataFrame,
) -> pd.DataFrame:
    strategy = metrics[metrics["view"] == "Strategy comparison"].copy()
    dynamic = _maybe_metric(strategy, "dynamic_delta", "es95_loss_mm")
    semi = _maybe_metric(strategy, "semi_static", "es95_loss_mm")
    residual = _maybe_metric(strategy, "semi_static_residual_delta", "es95_loss_mm")
    hw = _maybe_matrix_metric(model_risk, "hw_inner_hw_outer", "median_es95_loss_mm")
    smbm = _maybe_matrix_metric(model_risk, "hw_inner_smbm_outer", "median_es95_loss_mm")
    close = boundary_risk[boundary_risk["boundary_bucket"] == "close"] if not boundary_risk.empty else pd.DataFrame()
    far = boundary_risk[boundary_risk["boundary_bucket"] == "far"] if not boundary_risk.empty else pd.DataFrame()
    close_tail = float(close["tail_member_rate_pct"].mean()) if not close.empty else np.nan
    far_tail = float(far["tail_member_rate_pct"].mean()) if not far.empty else np.nan
    rows = [
        {
            "metric": "semi_static_es95_reduction_vs_dynamic_delta",
            "value": 100.0 * (dynamic - semi) / dynamic if np.isfinite(dynamic) and abs(dynamic) > 1.0e-12 else np.nan,
            "unit": "pct",
            "interpretation": "Tail loss reduction on identical SMBM outer paths.",
        },
        {
            "metric": "misspecification_penalty_hw_inner_smbm_outer",
            "value": smbm - hw if np.isfinite(smbm) and np.isfinite(hw) else np.nan,
            "unit": "USD mm",
            "interpretation": "Median ES95 difference between SMBM realized paths and matched HW paths.",
        },
        {
            "metric": "residual_overlay_es95_change_vs_semistatic",
            "value": residual - semi if np.isfinite(residual) and np.isfinite(semi) else np.nan,
            "unit": "USD mm",
            "interpretation": "Positive means the residual overlay worsened ES95.",
        },
        {
            "metric": "close_boundary_tail_rate_minus_far_boundary_tail_rate",
            "value": close_tail - far_tail if np.isfinite(close_tail) and np.isfinite(far_tail) else np.nan,
            "unit": "pct points",
            "interpretation": "Higher values indicate tail paths concentrate nearer the exercise boundary.",
        },
    ]
    return pd.DataFrame(rows)


def _tail_metric_columns() -> list[str]:
    return [
        "view",
        "label",
        "outer_model",
        "inner_model",
        "n_paths",
        "mean_loss_mm",
        "std_loss_mm",
        "var95_loss_mm",
        "es95_loss_mm",
        "es99_loss_mm",
        "rmse_mm",
        "mae_mm",
        "exercise_rate_pct",
        "mean_rebalances",
        "mean_transaction_cost_mm",
    ]


def _write_table(stem: Path, frame: pd.DataFrame, columns: list[str]) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(stem.with_suffix(".csv"), index=False)
    markdown = _markdown_table(frame[columns] if columns else frame)
    stem.with_suffix(".md").write_text(markdown, encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.2f}")
    return display.to_markdown(index=False) + "\n"


def _plot_loss_distribution(paths: pd.DataFrame, metrics: pd.DataFrame, stem: Path) -> None:
    _new_figure(figsize=(9.2, 5.4))
    ax = plt.gca()
    for case in STRATEGY_CASES:
        group = paths[paths["case"] == case]
        if group.empty:
            continue
        label = DISPLAY_NAMES[case]
        losses = np.sort(group["loss"].to_numpy(dtype=np.float64) / 1.0e6)
        y = np.arange(1, losses.size + 1) / losses.size
        ax.plot(losses, y, label=label, color=COLORS[label], linewidth=2.0)
        row = metrics[metrics["case"] == case].iloc[0]
        ax.axvline(row["var95_loss_mm"], color=COLORS[label], linestyle="--", alpha=0.35, linewidth=1.2)
    ax.set_title("Terminal loss distribution on identical SMBM paths", loc="left", fontweight="bold")
    ax.set_xlabel("Loss, USD mm")
    ax.set_ylabel("Empirical CDF")
    ax.legend(frameon=False, loc="lower right")
    _caption(ax, "Dashed vertical lines mark VaR95. Right tails are where hedge differences matter.")
    _save_figure(stem)


def _plot_strategy_tail_comparison(metrics: pd.DataFrame, stem: Path) -> None:
    frame = metrics.copy()
    frame["label"] = pd.Categorical(
        frame["label"],
        categories=[DISPLAY_NAMES[case] for case in STRATEGY_CASES],
        ordered=True,
    )
    frame = frame.sort_values("label")
    measures = ["es95_loss_mm", "es99_loss_mm", "rmse_mm", "mae_mm"]
    measure_labels = ["ES95", "ES99", "RMSE", "MAE"]
    _new_figure(figsize=(9.2, 5.2))
    ax = plt.gca()
    x = np.arange(len(frame))
    width = 0.18
    offsets = (np.arange(len(measures)) - (len(measures) - 1) / 2.0) * width
    palette = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    for idx, (measure, label) in enumerate(zip(measures, measure_labels, strict=True)):
        ax.bar(x + offsets[idx], frame[measure], width=width, label=label, color=palette[idx], alpha=0.9)
    ax.set_xticks(x, frame["label"].astype(str).tolist(), rotation=10, ha="right")
    ax.set_ylabel("USD mm")
    ax.set_title("Semi-static dominates tail risk; residual overlay is unstable here", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncols=4, loc="upper left")
    _caption(ax, "All strategies use identical SMBM physical outer paths and the same accounting engine.")
    _save_figure(stem)


def _plot_misspecification_seed_robustness(robustness: pd.DataFrame, stem: Path) -> None:
    frame = robustness[robustness["view"] == "Inner/outer comparison"].copy()
    order = [DISPLAY_NAMES[case] for case in MISSPEC_CASES]
    _new_figure(figsize=(9.2, 5.2))
    ax = plt.gca()
    positions = np.arange(len(order))
    for idx, label in enumerate(order):
        values = frame.loc[frame["label"] == label, "es95_loss_mm"].to_numpy(dtype=np.float64)
        if values.size == 0:
            continue
        ax.scatter(
            np.full(values.size, positions[idx]),
            values,
            color=COLORS[label],
            alpha=0.65,
            s=28,
            zorder=3,
        )
        q10, median, q90 = np.quantile(values, [0.1, 0.5, 0.9])
        ax.errorbar(
            positions[idx],
            median,
            yerr=np.asarray([[median - q10], [q90 - median]]),
            color="#222222",
            capsize=8,
            marker="o",
            linewidth=2.0,
            zorder=4,
        )
    ax.set_xticks(positions, order, rotation=15, ha="right")
    ax.set_ylabel("ES95 loss, USD mm")
    ax.set_title("Misspecification tail loss across seeds", loc="left", fontweight="bold")
    _caption(ax, "Dots are seed runs; black markers show median with 10-90% interval.")
    _save_figure(stem)


def _plot_exercise_boundary_scatter(boundary: pd.DataFrame, stem: Path) -> None:
    _new_figure(figsize=(8.8, 5.2))
    ax = plt.gca()
    if boundary.empty:
        ax.text(0.5, 0.5, "No boundary diagnostics available", ha="center", va="center")
        _save_figure(stem)
        return
    non_tail = boundary[~boundary["tail_loss_es95_member"].astype(bool)]
    tail = boundary[boundary["tail_loss_es95_member"].astype(bool)]
    ax.scatter(
        non_tail["min_abs_boundary_distance_mm"],
        non_tail["loss_mm"],
        color="#6f6f6f",
        alpha=0.28,
        s=18,
        label="Non-tail paths",
    )
    ax.scatter(
        tail["min_abs_boundary_distance_mm"],
        tail["loss_mm"],
        color="#d95f02",
        alpha=0.85,
        s=34,
        label="ES95 tail paths",
    )
    ax.set_xlabel("Minimum |continuation - exercise|, USD mm")
    ax.set_ylabel("Terminal loss, USD mm")
    ax.set_title("Terminal losses cluster by exercise-boundary proximity", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    _caption(ax, "One dot per path in the HW-inner / SMBM-outer semi-static case.")
    _save_figure(stem)


def _plot_semistatic_ladder_training(ladder: pd.DataFrame, training: pd.DataFrame | None, stem: Path) -> None:
    plt.close("all")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    fig, (ax_ladder, ax_train) = plt.subplots(1, 2, figsize=(11.0, 4.8), constrained_layout=True)
    if ladder.empty:
        ax_ladder.text(0.5, 0.5, "No ladder output", ha="center", va="center")
    else:
        ladder_plot = ladder.copy()
        ladder_plot["signed_quantity_mm"] = ladder_plot["quantity"] / 1.0e6
        summary = (
            ladder_plot.groupby(["step_index", "instrument_family"], as_index=False)["signed_quantity_mm"]
            .sum()
            .sort_values(["step_index", "instrument_family"])
        )
        families = summary["instrument_family"].unique().tolist()
        x = np.arange(summary["step_index"].nunique())
        width = 0.8 / max(len(families), 1)
        for idx, family in enumerate(families):
            part = summary[summary["instrument_family"] == family]
            values = [
                float(part.loc[part["step_index"] == step, "signed_quantity_mm"].sum())
                for step in sorted(summary["step_index"].unique())
            ]
            ax_ladder.bar(x + idx * width, values, width=width, label=family)
        ax_ladder.set_xticks(x + width * (len(families) - 1) / 2.0, [str(int(v)) for v in sorted(summary["step_index"].unique())])
        ax_ladder.set_xlabel("Semi-static stage")
        ax_ladder.set_ylabel("Signed quantity, mm")
        ax_ladder.set_title("Semi-static ladder by stage", loc="left", fontweight="bold")
        ax_ladder.legend(frameon=False)
    if training is None or training.empty:
        ax_train.text(0.5, 0.5, "No training diagnostics", ha="center", va="center")
    else:
        train = training.copy()
        ax_train.plot(train["step_index"], train["mae"] / 1.0e6, marker="o", label="MAE")
        ax_train.plot(train["step_index"], np.sqrt(train["mse"]) / 1.0e6, marker="o", label="RMSE")
        ax_train.set_xlabel("Semi-static stage")
        ax_train.set_ylabel("Fit error, USD mm")
        ax_train.set_title("Training fit by exercise stage", loc="left", fontweight="bold")
        ax_train.legend(frameon=False)
    fig.text(0.01, -0.02, "Ladder and fit diagnostics come from the same fresh semi-static run.", fontsize=9, color="#555555")
    _save_figure(stem)


def _plot_tail_frontier(metrics: pd.DataFrame, stem: Path) -> None:
    _new_figure(figsize=(8.8, 5.2))
    ax = plt.gca()
    if metrics.empty:
        ax.text(0.5, 0.5, "No hedge policy metrics available", ha="center", va="center")
        _save_figure(stem)
        return
    frame = metrics.copy()
    for _, row in frame.iterrows():
        label = str(row["label"])
        ax.scatter(
            row["mean_rebalances"],
            row["es95_loss_mm"],
            s=70,
            color=COLORS.get(label, "#555555"),
            alpha=0.9,
        )
        ax.annotate(label, (row["mean_rebalances"], row["es95_loss_mm"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Mean rebalances per path")
    ax.set_ylabel("ES95 loss, USD mm")
    ax.set_title("Tail-risk / turnover frontier", loc="left", fontweight="bold")
    _caption(ax, "Dynamic variants move along a turnover axis; semi-static performance is judged after its ladder is in place.")
    _save_figure(stem)


def _plot_model_risk_heatmap(matrix: pd.DataFrame, stem: Path) -> None:
    _new_figure(figsize=(8.6, 4.8))
    ax = plt.gca()
    if matrix.empty:
        ax.text(0.5, 0.5, "No model-risk matrix available", ha="center", va="center")
        _save_figure(stem)
        return
    frame = matrix.copy()
    values = frame[["median_es95_loss_mm", "median_rmse_mm"]].to_numpy(dtype=np.float64)
    image = ax.imshow(values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(np.arange(frame.shape[0]), frame["label"].astype(str).tolist())
    ax.set_xticks([0, 1], ["Median ES95", "Median RMSE"])
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            ax.text(col, row, f"{values[row, col]:.1f}", ha="center", va="center", color="#222222", fontsize=9)
    ax.set_title("Inner/outer model-risk matrix", loc="left", fontweight="bold")
    plt.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="USD mm")
    _caption(ax, "Rows are semi-static hedges evaluated under different inner/outer model pairings across seeds.")
    _save_figure(stem)


def _plot_pnl_explain_summary(summary: pd.DataFrame, stem: Path) -> None:
    _new_figure(figsize=(9.2, 5.0))
    ax = plt.gca()
    total = summary[summary["component"] == "total"].copy()
    if total.empty:
        ax.text(0.5, 0.5, "No PnL explain data available", ha="center", va="center")
        _save_figure(stem)
        return
    x = np.arange(total.shape[0])
    width = 0.25
    ax.bar(x - width, total["rmse_held_pnl_mm"], width=width, label="Held PnL RMSE", color="#4c78a8")
    ax.bar(x, total["rmse_explained_pnl_mm"], width=width, label="Explained RMSE", color="#54a24b")
    ax.bar(x + width, total["rmse_residual_pnl_mm"], width=width, label="Residual RMSE", color="#d95f02")
    ax.set_xticks(x, total["interval_kind"].astype(str).tolist())
    ax.set_ylabel("USD mm")
    ax.set_title("Rate-factor PnL explain by interval", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncols=3, loc="upper left")
    _caption(ax, "A compact level/slope/curvature explain is built from logged pathwise wealth and realized curve moves.")
    _save_figure(stem)


def _plot_boundary_risk_summary(summary: pd.DataFrame, stem: Path) -> None:
    _new_figure(figsize=(9.0, 5.0))
    ax = plt.gca()
    if summary.empty:
        ax.text(0.5, 0.5, "No boundary risk summary available", ha="center", va="center")
        _save_figure(stem)
        return
    frame = (
        summary.groupby("boundary_bucket", as_index=False)
        .agg(es95_loss_mm=("es95_loss_mm", "mean"), tail_member_rate_pct=("tail_member_rate_pct", "mean"))
        .copy()
    )
    order = ["close", "middle", "far", "unknown"]
    frame["order"] = frame["boundary_bucket"].map({label: idx for idx, label in enumerate(order)}).fillna(99)
    frame = frame.sort_values("order")
    ax.bar(frame["boundary_bucket"], frame["es95_loss_mm"], color=["#d95f02", "#f58518", "#54a24b"][: frame.shape[0]])
    ax.set_xlabel("Exercise-boundary distance bucket")
    ax.set_ylabel("Average ES95 loss across exercise dates, USD mm")
    ax.set_title("Residual risk by boundary proximity", loc="left", fontweight="bold")
    for idx, row in frame.reset_index(drop=True).iterrows():
        ax.text(idx, row["es95_loss_mm"], f"{row['tail_member_rate_pct']:.1f}% tail", ha="center", va="bottom", fontsize=8)
    _caption(ax, "Buckets use active exercise-monitor rows from the HW-inner / SMBM-outer case.")
    _save_figure(stem)


def _new_figure(*, figsize: tuple[float, float]) -> None:
    plt.close("all")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    plt.figure(figsize=figsize, constrained_layout=True)


def _caption(ax, text: str) -> None:
    ax.text(0.0, -0.2, text, transform=ax.transAxes, fontsize=9, color="#555555", va="top")


def _save_figure(stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(stem.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.savefig(stem.with_suffix(".svg"), bbox_inches="tight")
    plt.close()


def _write_mini_writeup(
    paths: AssetPaths,
    args: argparse.Namespace,
    metrics: pd.DataFrame,
    robustness: pd.DataFrame,
    boundary: pd.DataFrame,
    case_study: pd.DataFrame,
) -> None:
    strategy = metrics[metrics["view"] == "Strategy comparison"].copy()
    dynamic = _metric(strategy, "dynamic_delta", "es95_loss_mm")
    semi = _metric(strategy, "semi_static", "es95_loss_mm")
    residual = _metric(strategy, "semi_static_residual_delta", "es95_loss_mm")
    robust_misspec = robustness[(robustness["view"] == "Inner/outer comparison") & (robustness["case"] == "hw_inner_smbm_outer")]
    robust_hw = robustness[(robustness["view"] == "Inner/outer comparison") & (robustness["case"] == "hw_inner_hw_outer")]
    misspec_median = robust_misspec["es95_loss_mm"].median()
    hw_median = robust_hw["es95_loss_mm"].median()
    near_tail = float(boundary["tail_loss_es95_member"].mean() * 100.0) if not boundary.empty else np.nan
    text = f"""# README Asset Notes

Generated with `{args.profile}` profile by `docs/readme_assets/generate_readme_assets.py`.
The evidence package uses fresh current-code runs under physical outer dynamics and configured compact curve/volatility inputs. It is meant to check hedge behavior, not to claim live-market calibration.

On the primary seed, dynamic delta ES95 loss is {dynamic:.2f} USD mm versus {semi:.2f} USD mm for the semi-static hedge. The residual-delta overlay worsens ES95 to {residual:.2f} USD mm in this setup, which is an observed instability rather than a successful improvement.

Across the seed sweep, the median ES95 loss for HW-inner / SMBM-outer semi-static hedging is {misspec_median:.2f} USD mm, compared with {hw_median:.2f} USD mm for the matched HW-inner / HW-outer case. That is the misspecification comparison used in the README.

The boundary scatter is path-level: one row per path with the minimum observed exercise-boundary distance and terminal loss. The ES95 tail membership rate is {near_tail:.1f}% by construction at the path level, while the figure shows whether those tail paths live near the exercise boundary.

The case-study package also writes `case_study_summary`, `hedge_policy_metrics`, `model_risk_matrix`, `pnl_explain_summary`, `boundary_risk_summary`, and `residual_hedgeability` tables.
"""
    (paths.asset_dir / "mini_writeup.md").write_text(text, encoding="utf-8")


def _write_readme_section(paths: AssetPaths, metrics: pd.DataFrame, case_study: pd.DataFrame) -> None:
    strategy = metrics[metrics["view"] == "Strategy comparison"].copy()
    dynamic = _metric(strategy, "dynamic_delta", "es95_loss_mm")
    semi = _metric(strategy, "semi_static", "es95_loss_mm")
    residual = _metric(strategy, "semi_static_residual_delta", "es95_loss_mm")
    reduction = _maybe_case_metric(case_study, "semi_static_es95_reduction_vs_dynamic_delta")
    misspec_penalty = _maybe_case_metric(case_study, "misspecification_penalty_hw_inner_smbm_outer")
    text = f"""## Bermudan Hedging Results Snapshot

These figures are generated from fresh current-code runs under physical outer dynamics and configured compact inputs.

Headline case-study numbers:

- Semi-static ES95 reduction versus dynamic delta: {reduction:.2f}%.
- HW-inner / SMBM-outer misspecification penalty: {misspec_penalty:.2f} USD mm median ES95.
- Residual-delta overlay ES95: {residual:.2f} USD mm versus {semi:.2f} USD mm for the semi-static hedge.

![Terminal loss distribution](docs/readme_assets/figures/loss_distribution.png)

The full loss distribution is the main evidence. On identical SMBM paths, dynamic delta has ES95 loss of {dynamic:.2f} USD mm versus {semi:.2f} USD mm for semi-static. The residual-delta overlay worsens ES95 to {residual:.2f} USD mm here, so it is treated as an observed instability rather than a successful enhancement.

![Strategy tail comparison](docs/readme_assets/figures/strategy_tail_comparison.png)

Tail metrics and RMSE/MAE are reported together so the semi-static baseline is not judged by one average number.

![Tail frontier](docs/readme_assets/figures/tail_frontier.png)

The frontier compares tail loss with mean rebalances, so higher trading intensity is visible rather than hidden.

![Misspecification robustness](docs/readme_assets/figures/misspecification_seed_robustness.png)

The misspecification result is shown across seeds: matched HW paths and SMBM realized paths produce different semi-static tail loss profiles.

![Exercise-boundary scatter](docs/readme_assets/figures/exercise_boundary_scatter.png)

Residual risk is inspected path-by-path using terminal loss and minimum distance to the exercise boundary.

![Semi-static ladder and training](docs/readme_assets/figures/semistatic_ladder_training.png)

The semi-static hedge is exposed as a ladder with stage-level training diagnostics rather than a black-box strategy.

Detailed tables are in `docs/readme_assets/case_study_summary.md`, `docs/readme_assets/hedge_policy_metrics.md`, `docs/readme_assets/model_risk_matrix.md`, and `docs/readme_assets/source_data/`.
"""
    (paths.asset_dir / "readme_section.md").write_text(text, encoding="utf-8")


def _write_manifest(
    paths: AssetPaths,
    args: argparse.Namespace,
    tail_metrics: pd.DataFrame,
    robustness: pd.DataFrame,
    calibration: pd.DataFrame,
    ladder: pd.DataFrame,
    boundary: pd.DataFrame,
    case_study: pd.DataFrame,
    hedge_policy: pd.DataFrame,
    model_risk: pd.DataFrame,
    pnl_explain: pd.DataFrame,
    boundary_risk: pd.DataFrame,
    residual_hedgeability: pd.DataFrame,
) -> None:
    manifest = {
        "generated_by": "docs/readme_assets/generate_readme_assets.py",
        "profile": args.profile,
        "n_paths": int(args.n_paths),
        "training_paths": int(args.training_paths),
        "epochs": int(args.epochs),
        "seed_sweep": list(args.seed_sweep),
        "raw_runs_kept": bool(args.keep_runs),
        "figures": [
            "figures/loss_distribution.png",
            "figures/loss_distribution.svg",
            "figures/strategy_tail_comparison.png",
            "figures/strategy_tail_comparison.svg",
            "figures/misspecification_seed_robustness.png",
            "figures/misspecification_seed_robustness.svg",
            "figures/exercise_boundary_scatter.png",
            "figures/exercise_boundary_scatter.svg",
            "figures/semistatic_ladder_training.png",
            "figures/semistatic_ladder_training.svg",
            "figures/tail_frontier.png",
            "figures/tail_frontier.svg",
            "figures/model_risk_heatmap.png",
            "figures/model_risk_heatmap.svg",
            "figures/pnl_explain_summary.png",
            "figures/pnl_explain_summary.svg",
            "figures/boundary_risk_summary.png",
            "figures/boundary_risk_summary.svg",
        ],
        "tables": {
            "tail_metrics": "tail_metrics.csv",
            "robustness_metrics": "robustness_metrics.csv",
            "calibration_diagnostics": "calibration_diagnostics.csv",
            "semistatic_ladder": "semistatic_ladder.csv",
            "boundary_path_diagnostics": "boundary_path_diagnostics.csv",
            "case_study_summary": "case_study_summary.csv",
            "hedge_policy_metrics": "hedge_policy_metrics.csv",
            "model_risk_matrix": "model_risk_matrix.csv",
            "pnl_explain_summary": "pnl_explain_summary.csv",
            "boundary_risk_summary": "boundary_risk_summary.csv",
            "residual_hedgeability": "residual_hedgeability.csv",
            "tail_metrics_rows": int(tail_metrics.shape[0]),
            "robustness_rows": int(robustness.shape[0]),
            "calibration_rows": int(calibration.shape[0]),
            "ladder_rows": int(ladder.shape[0]),
            "boundary_path_rows": int(boundary.shape[0]),
            "case_study_rows": int(case_study.shape[0]),
            "hedge_policy_rows": int(hedge_policy.shape[0]),
            "model_risk_rows": int(model_risk.shape[0]),
            "pnl_explain_rows": int(pnl_explain.shape[0]),
            "boundary_risk_rows": int(boundary_risk.shape[0]),
            "residual_hedgeability_rows": int(residual_hedgeability.shape[0]),
        },
    }
    (paths.asset_dir / "case_study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (paths.source_dir / "case_study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (paths.source_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (paths.asset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _metric(frame: pd.DataFrame, case: str, column: str) -> float:
    return float(frame.loc[frame["case"] == case, column].iloc[0])


def _maybe_metric(frame: pd.DataFrame, case: str, column: str) -> float:
    values = frame.loc[frame["case"] == case, column]
    return float(values.iloc[0]) if not values.empty else float("nan")


def _maybe_matrix_metric(frame: pd.DataFrame, case: str, column: str) -> float:
    values = frame.loc[frame["case"] == case, column]
    return float(values.iloc[0]) if not values.empty else float("nan")


def _maybe_case_metric(frame: pd.DataFrame, metric: str) -> float:
    values = frame.loc[frame["metric"] == metric, "value"]
    return float(values.iloc[0]) if not values.empty else float("nan")


def _rmse(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    return float(np.sqrt(np.mean(values * values))) if values.size else float("nan")


def _variance_reduction(original: np.ndarray, residual: np.ndarray) -> float:
    original = np.asarray(original, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    if original.size == 0:
        return float("nan")
    base = float(np.var(original))
    if base <= 1.0e-24:
        return float("nan")
    return float(100.0 * (1.0 - np.var(residual) / base))


def _expected_shortfall(loss: np.ndarray, level: float) -> float:
    if loss.size == 0:
        return float("nan")
    var = float(np.quantile(loss, level))
    tail = loss[loss >= var]
    return float(np.mean(tail)) if tail.size else var


if __name__ == "__main__":
    main()
