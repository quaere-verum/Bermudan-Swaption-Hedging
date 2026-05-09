"""Semi-static Bermudan training result and compatibility entrypoint."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rates_hedging.hedges.semi_static.diagnostics import SemiStaticFitDiagnostics, compute_boundary_weights
from rates_hedging.hedges.semi_static.ladder import SemiStaticPortfolioStep


@dataclass(frozen=True)
class BermudanTrainingResult:
    """Trained semi-static hedge ladder and its practitioner diagnostics."""

    direct_price: float
    portfolio_ladder: list[SemiStaticPortfolioStep]
    continuation_values_by_date: list[np.ndarray]
    exercise_values_by_date: list[np.ndarray]
    fit_diagnostics_by_date: list[SemiStaticFitDiagnostics]

    def training_diagnostics_frame(self) -> pd.DataFrame:
        rows = []
        for diagnostics in self.fit_diagnostics_by_date:
            rows.append(
                {
                    "step_index": diagnostics.step_index,
                    "start_time": diagnostics.start_time,
                    "exercise_time": diagnostics.exercise_time,
                    "mae": diagnostics.mae,
                    "mse": diagnostics.mse,
                    "initial_mse": diagnostics.initial_mse,
                    "n_samples": diagnostics.n_samples,
                    "n_hidden": diagnostics.n_hidden,
                    "n_epochs": diagnostics.n_epochs,
                    "batch_size": diagnostics.batch_size,
                    "learning_rate": diagnostics.learning_rate,
                    "feature_means": json.dumps(diagnostics.feature_means.tolist()),
                    "feature_stds": json.dumps(diagnostics.feature_stds.tolist()),
                    "target_std": diagnostics.target_std,
                    "boundary_weighting_used": diagnostics.boundary_weighting_used,
                    "weight_min": diagnostics.weight_min,
                    "weight_mean": diagnostics.weight_mean,
                    "weight_max": diagnostics.weight_max,
                    "effective_sample_size": diagnostics.effective_sample_size,
                    "fraction_weight_gt_2": diagnostics.fraction_weight_gt_2,
                    "fraction_weight_gt_5": diagnostics.fraction_weight_gt_5,
                    "unweighted_train_mse": diagnostics.unweighted_train_mse,
                    "weighted_train_mse": diagnostics.weighted_train_mse,
                    "unweighted_validation_mse": diagnostics.unweighted_validation_mse,
                    "weighted_validation_mse": diagnostics.weighted_validation_mse,
                    "near_boundary_validation_mse": diagnostics.near_boundary_validation_mse,
                    "boundary_eta": diagnostics.boundary_eta,
                    "lambda_boundary": diagnostics.lambda_boundary,
                    "validation_fraction": diagnostics.validation_fraction,
                }
            )
        return pd.DataFrame(rows)

    def boundary_weighting_frame(self) -> pd.DataFrame:
        rows = []
        for diagnostics in self.fit_diagnostics_by_date:
            rows.append(
                {
                    "step_index": diagnostics.step_index,
                    "start_time": diagnostics.start_time,
                    "exercise_time": diagnostics.exercise_time,
                    "boundary_weighting_used": diagnostics.boundary_weighting_used,
                    "lambda_boundary": diagnostics.lambda_boundary,
                    "boundary_eta": diagnostics.boundary_eta,
                    "weight_min": diagnostics.weight_min,
                    "weight_mean": diagnostics.weight_mean,
                    "weight_max": diagnostics.weight_max,
                    "effective_sample_size": diagnostics.effective_sample_size,
                    "fraction_weight_gt_2": diagnostics.fraction_weight_gt_2,
                    "fraction_weight_gt_5": diagnostics.fraction_weight_gt_5,
                    "unweighted_train_mse": diagnostics.unweighted_train_mse,
                    "weighted_train_mse": diagnostics.weighted_train_mse,
                    "unweighted_validation_mse": diagnostics.unweighted_validation_mse,
                    "weighted_validation_mse": diagnostics.weighted_validation_mse,
                    "near_boundary_validation_mse": diagnostics.near_boundary_validation_mse,
                    "validation_fraction": diagnostics.validation_fraction,
                    "n_samples": diagnostics.n_samples,
                }
            )
        return pd.DataFrame(rows)

    def boundary_weighting_stage_records(self) -> dict[str, dict[str, Any]]:
        return {
            f"stage_{diagnostics.step_index}_boundary_weights": {
                "step_index": diagnostics.step_index,
                "start_time": diagnostics.start_time,
                "exercise_time": diagnostics.exercise_time,
                "boundary_weighting_used": diagnostics.boundary_weighting_used,
                "lambda_boundary": diagnostics.lambda_boundary,
                "boundary_eta": diagnostics.boundary_eta,
                "weight_min": diagnostics.weight_min,
                "weight_mean": diagnostics.weight_mean,
                "weight_max": diagnostics.weight_max,
                "effective_sample_size": diagnostics.effective_sample_size,
                "fraction_weight_gt_2": diagnostics.fraction_weight_gt_2,
                "fraction_weight_gt_5": diagnostics.fraction_weight_gt_5,
                "unweighted_train_mse": diagnostics.unweighted_train_mse,
                "weighted_train_mse": diagnostics.weighted_train_mse,
                "unweighted_validation_mse": diagnostics.unweighted_validation_mse,
                "weighted_validation_mse": diagnostics.weighted_validation_mse,
                "near_boundary_validation_mse": diagnostics.near_boundary_validation_mse,
                "validation_fraction": diagnostics.validation_fraction,
                "n_samples": diagnostics.n_samples,
                "n_hidden": diagnostics.n_hidden,
                "n_epochs": diagnostics.n_epochs,
                "batch_size": diagnostics.batch_size,
                "learning_rate": diagnostics.learning_rate,
            }
            for diagnostics in self.fit_diagnostics_by_date
        }

    def portfolio_ladder_frame(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for step in self.portfolio_ladder:
            for maturity, quantity in zip(step.bond_maturities, step.bond_quantities, strict=True):
                rows.append(
                    {
                        "step_index": step.step_index,
                        "start_time": step.start_time,
                        "exercise_time": step.exercise_time,
                        "term_type": "bond",
                        "quantity": quantity,
                        "maturity": maturity,
                        "expiry": np.nan,
                        "strike": np.nan,
                    }
                )
            for option_type, expiry, maturity, strike, quantity in zip(
                step.option_types,
                step.option_expiries,
                step.option_bond_maturities,
                step.option_strikes,
                step.option_quantities,
                strict=True,
            ):
                rows.append(
                    {
                        "step_index": step.step_index,
                        "start_time": step.start_time,
                        "exercise_time": step.exercise_time,
                        "term_type": option_type,
                        "quantity": quantity,
                        "maturity": maturity,
                        "expiry": expiry,
                        "strike": strike,
                    }
                )
            if step.explicit_quantities.size and step.explicit_metadata is not None:
                for row, quantity in zip(step.explicit_metadata.to_dict(orient="records"), step.explicit_quantities, strict=True):
                    rows.append(
                        {
                            "step_index": step.step_index,
                            "start_time": step.start_time,
                            "exercise_time": step.exercise_time,
                            "term_type": row.get("instrument_class", "explicit"),
                            "quantity": float(quantity),
                            "maturity": row.get("maturity", np.nan),
                            "expiry": row.get("expiry", np.nan),
                            "strike": row.get("strike", np.nan),
                            "instrument_id": row.get("instrument_id"),
                            "component": row.get("component"),
                            "option_type": row.get("option_type"),
                        }
                    )
        return pd.DataFrame(rows)

    def semistatic_instrument_universe_summary_frame(self) -> pd.DataFrame:
        rows = []
        for step in self.portfolio_ladder:
            if step.instrument_fit_summary is not None:
                row = dict(step.instrument_fit_summary)
                row["largest_abs_positions"] = json.dumps(row.get("largest_abs_positions", []))
                for key in (
                    "singular_values",
                    "alpha_grid",
                    "lambda_grid",
                    "train_mse_by_alpha",
                    "validation_mse_by_alpha",
                    "feature_means",
                    "feature_stds",
                    "prune_reasons",
                    "instrument_type_counts",
                ):
                    if key in row and not isinstance(row[key], str):
                        row[key] = json.dumps(row.get(key, []))
                rows.append(row)
        return pd.DataFrame(rows)

    def semistatic_instrument_stage_tables(self) -> dict[str, pd.DataFrame]:
        tables = {}
        for step in self.portfolio_ladder:
            if step.explicit_metadata is None:
                continue
            frame = step.explicit_metadata.copy()
            if step.explicit_quantities.size:
                frame["fitted_weight"] = step.explicit_quantities
                frame["abs_fitted_weight"] = np.abs(step.explicit_quantities)
            tables[f"stage_{step.step_index}_instrument_summary"] = frame
        return tables

    def semistatic_instrument_stage_summaries(self) -> dict[str, dict[str, Any]]:
        records = {}
        for step in self.portfolio_ladder:
            if step.instrument_fit_summary is not None:
                records[f"stage_{step.step_index}_fit_summary"] = dict(step.instrument_fit_summary)
        return records


def __getattr__(name: str) -> object:
    if name == "train_bermudan_swaption_semi_static":
        from rates_hedging.hedges.semi_static.paper import train_bermudan_swaption_semi_static

        return train_bermudan_swaption_semi_static
    raise AttributeError(name)


__all__ = [
    "BermudanTrainingResult",
    "SemiStaticFitDiagnostics",
    "SemiStaticPortfolioStep",
    "compute_boundary_weights",
    "train_bermudan_swaption_semi_static",
]
