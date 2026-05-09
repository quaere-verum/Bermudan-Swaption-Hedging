from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from rates_hedging.accounting.engine import (
    accrue_cash,
    apply_coupon_cashflows,
    execute_rebalance,
    initialize_accounting_state,
    portfolio_wealth,
)
from rates_hedging.accounting.results import HedgingRunResult
from rates_hedging.analytics.metrics import compute_hedging_metrics
from rates_hedging.analytics.reports import save_run_outputs
from rates_hedging.core.artifacts import OuterSimulationArtifacts
from rates_hedging.core.artifacts import make_config_hash
from rates_hedging.simulation.shared_artifacts import (
    ExercisePolicyArtifact,
    TargetPremiumArtifact,
    load_exercise_policy_artifact,
    load_target_premium_artifact,
)
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.pricing.batch import coupon_matrix as _pricing_coupon_matrix
from rates_hedging.pricing.batch import hedge_values_matrix as _pricing_hedge_values_matrix
from rates_hedging.pricing.lifecycle import expired_instrument_mask as _expired_instrument_mask
from rates_hedging.pricing.lifecycle import instrument_end_time as _instrument_end_time
from rates_hedging.pricing.lifecycle import zero_expired_positions as _zero_expired_positions
from rates_hedging.reports.residual_diagnostics import build_residual_diagnostics_frame, build_risk_explain_frame
from rates_hedging.reports.strategy_comparison import metrics_comparison_frame
from rates_hedging.simulation.accounting import position_frame as _position_frame
from rates_hedging.simulation.exercise import (
    exercise_index_map as _exercise_index_map,
    resolve_exercise_event,
    schedule_mask,
    settlement_index,
    train_schedule_mask,
)
from rates_hedging.simulation.experiment import (
    HedgingExperimentSpec,
    build_inner_model,
    build_instrument,
    build_realized_pricing_model,
    build_strategy,
    build_transaction_cost_model,
)


def hedge_values_matrix(hedge_instruments, state, inner_model) -> np.ndarray:
    """Value all hedge instruments in a single matrix."""

    return _pricing_hedge_values_matrix(hedge_instruments, state, inner_model)


def coupon_matrix(hedge_instruments, start_state, end_state, inner_model) -> np.ndarray:
    """Compute interval coupon cashflows for all hedge instruments."""

    return _pricing_coupon_matrix(hedge_instruments, start_state, end_state, inner_model)


def instrument_end_time(instrument) -> float | None:
    return _instrument_end_time(instrument)


def expired_instrument_mask(hedge_instruments, time: float) -> np.ndarray:
    return _expired_instrument_mask(hedge_instruments, time)


def zero_expired_positions(positions: np.ndarray, hedge_instruments, time: float) -> None:
    _zero_expired_positions(positions, hedge_instruments, time)


def run_hedging_experiment(
    target,
    hedge_instruments,
    strategy,
    inner_model,
    outer_artifacts: OuterSimulationArtifacts,
    config: Mapping[str, Any],
    output_dir: Path | None = None,
    target_premium_override: np.ndarray | TargetPremiumArtifact | None = None,
    exercise_policy: ExercisePolicyArtifact | None = None,
    realized_pricing_model=None,
) -> HedgingRunResult:
    """Run a vectorized hedging experiment on shared outer artifacts."""

    times = outer_artifacts.times
    end_idx = settlement_index(times, target.maturity_time)
    rebalance_mask = schedule_mask(times, config["strategy"], end_idx)
    retrain_mask = train_schedule_mask(times, config["strategy"], end_idx)
    is_bermudan = isinstance(target, BermudanSwaption)
    exercise_index_map = _exercise_index_map(times, target.exercise_times) if is_bermudan else {}

    state0 = outer_artifacts.state_batch(0)
    if realized_pricing_model is None:
        realized_pricing_model = build_realized_pricing_model(config, outer_artifacts, inner_model)
    tc_model = build_transaction_cost_model(config.get("accounting", {}))
    target_position = config.get("accounting", {}).get("target_position", "short")
    if target_position != "short":
        raise ValueError("Phase 1 currently supports short-target convention only.")
    shared_artifacts_config = config.get("shared_artifacts", {})
    target_hash = make_config_hash(config["target"]) if "target" in config else None
    inner_model_hash = make_config_hash(config["inner_model"]) if "inner_model" in config else None
    outer_artifact_hash = outer_artifacts.metadata.get("config_hash")
    if target_premium_override is None and shared_artifacts_config.get("target_premium_directory"):
        target_premium_override = load_target_premium_artifact(Path(shared_artifacts_config["target_premium_directory"]))
    if exercise_policy is None and shared_artifacts_config.get("exercise_policy_directory"):
        exercise_policy = load_exercise_policy_artifact(Path(shared_artifacts_config["exercise_policy_directory"]))
    if isinstance(target_premium_override, TargetPremiumArtifact):
        target_premium_override.validate(
            n_paths=state0.n_paths,
            target_hash=target_hash,
            inner_model_hash=inner_model_hash,
            outer_artifact_hash=outer_artifact_hash,
        )
        target_premium_override_values: np.ndarray | None = target_premium_override.values
    elif target_premium_override is not None:
        target_premium_override_values = np.asarray(target_premium_override, dtype=np.float64)
        if target_premium_override_values.shape != (state0.n_paths,):
            raise ValueError(
                f"target_premium_override has shape {target_premium_override_values.shape}, "
                f"expected {(state0.n_paths,)}."
            )
    else:
        target_premium_override_values = None
    if exercise_policy is not None:
        exercise_policy.validate(
            n_paths=state0.n_paths,
            times=times,
            target_hash=target_hash,
            inner_model_hash=inner_model_hash,
            outer_artifact_hash=outer_artifact_hash,
        )

    configured_hedge_instruments = list(hedge_instruments)
    strategy.on_train_time(
        time_idx=0,
        target=target,
        hedge_instruments=configured_hedge_instruments,
        state=state0,
        inner_model=inner_model,
        outer_artifacts=outer_artifacts,
    )
    generated_hedge_instruments = strategy.generated_hedge_instruments()
    hedge_instruments = generated_hedge_instruments + configured_hedge_instruments
    accounting = initialize_accounting_state(state0.n_paths, len(hedge_instruments))

    strategy_target_premium_override = strategy.initial_target_premium_batch(state0)
    if target_premium_override_values is not None:
        target_premium = target_premium_override_values
    elif strategy_target_premium_override is None:
        target_premium = inner_model.value_batch(target, state0.time, state0)
    else:
        target_premium = strategy_target_premium_override
    accounting.cash += target_premium

    initial_positions = strategy.initialize_batch(target, hedge_instruments, state0, inner_model)
    initial_hedge_values = hedge_values_matrix(hedge_instruments, state0, realized_pricing_model)
    execute_rebalance(accounting, initial_positions, initial_hedge_values, tc_model)

    logging_level = int(config.get("accounting", {}).get("logging_level", 1))
    sparse_frames: list[pd.DataFrame] = []
    position_frames: list[pd.DataFrame] = []
    exercise_boundary_frames: list[pd.DataFrame] = []
    active_mask = np.ones(state0.n_paths, dtype=bool)
    exercised = np.zeros(state0.n_paths, dtype=bool)
    exercise_time_idx = np.full(state0.n_paths, -1, dtype=np.int64)
    target_settlement_value = np.zeros(state0.n_paths, dtype=np.float64)
    policy_target_settlement_value = np.zeros(state0.n_paths, dtype=np.float64)

    if logging_level >= 2:
        initial_target_values = (
            np.zeros(state0.n_paths, dtype=np.float64)
            if is_bermudan
            else realized_pricing_model.value_batch(target, state0.time, state0)
        )
        position_frames.append(
            _position_frame(
                time_idx=0,
                state=state0,
                hedge_instruments=hedge_instruments,
                accounting=accounting,
                hedge_values=initial_hedge_values,
                target_values=initial_target_values,
                target_settlement_value=np.zeros(state0.n_paths, dtype=np.float64),
                target_settlement_applied_mask=np.zeros(state0.n_paths, dtype=bool),
                active_mask=active_mask.copy(),
                exercised=exercised.copy(),
            )
        )

    for time_idx in range(0, end_idx):
        state_start = outer_artifacts.state_batch(time_idx)
        state_end = outer_artifacts.state_batch(time_idx + 1)
        accrue_cash(accounting, state_start.cash_numeraire, state_end.cash_numeraire)
        apply_coupon_cashflows(
            accounting,
            coupon_matrix(hedge_instruments, state_start, state_end, realized_pricing_model),
        )
        zero_expired_positions(accounting.positions, hedge_instruments, state_end.time)

        if logging_level >= 2:
            hedge_values = hedge_values_matrix(hedge_instruments, state_end, realized_pricing_model)
            hedge_mtm = (accounting.positions * hedge_values).sum(axis=1)
            if is_bermudan:
                target_values = np.full(state_end.n_paths, np.nan, dtype=np.float64)
            else:
                target_values = realized_pricing_model.value_batch(target, state_end.time, state_end)
            wealth = portfolio_wealth(accounting.cash, accounting.positions, hedge_values)
            sparse_frames.append(
                pd.DataFrame(
                    {
                        "path_id": state_end.path_indices,
                        "time_idx": time_idx + 1,
                        "time": state_end.time,
                        "cash": accounting.cash,
                        "hedge_mtm": hedge_mtm,
                        "target_mtm": target_values,
                        "wealth_before_target_settlement": wealth,
                        "transaction_costs_to_date": accounting.total_transaction_costs,
                    }
                )
            )

        if is_bermudan and (time_idx + 1) in exercise_index_map:
            (
                exercise_mask,
                policy_target_settlement_event,
                target_settlement_event,
                exercise_boundary_event,
            ) = resolve_exercise_event(
                time_idx=time_idx + 1,
                target=target,
                state=state_end,
                strategy=strategy,
                inner_model=inner_model,
                realized_pricing_model=realized_pricing_model,
                active_mask=active_mask,
                exercise_policy=exercise_policy,
            )
            exercise_boundary_frames.append(exercise_boundary_event)
            accounting.cash[exercise_mask] -= target_settlement_event[exercise_mask]
            if np.any(exercise_mask):
                target_positions = accounting.positions.copy()
                target_positions[exercise_mask, :] = 0.0
                execute_rebalance(
                    accounting,
                    target_positions,
                    hedge_values_matrix(hedge_instruments, state_end, realized_pricing_model),
                    tc_model,
                )
            target_settlement_value[exercise_mask] = target_settlement_event[exercise_mask]
            policy_target_settlement_value[exercise_mask] = policy_target_settlement_event[exercise_mask]
            exercised[exercise_mask] = True
            exercise_time_idx[exercise_mask] = time_idx + 1
            active_mask = active_mask & ~exercise_mask
            if time_idx + 1 == end_idx:
                active_mask[:] = False

        if time_idx + 1 == end_idx:
            continue

        if retrain_mask[time_idx + 1]:
            strategy.on_train_time(
                time_idx=time_idx + 1,
                target=target,
                hedge_instruments=hedge_instruments,
                state=state_end,
                inner_model=inner_model,
                outer_artifacts=outer_artifacts,
            )

        if rebalance_mask[time_idx + 1]:
            target_positions = strategy.rebalance_batch(
                time_idx=time_idx + 1,
                target=target,
                hedge_instruments=hedge_instruments,
                state=state_end,
                inner_model=inner_model,
                current_positions=accounting.positions.copy(),
            )
            target_positions[~active_mask, :] = 0.0
            execute_rebalance(
                accounting,
                target_positions,
                hedge_values_matrix(hedge_instruments, state_end, realized_pricing_model),
                tc_model,
            )

        if logging_level >= 2:
            target_values = (
                np.zeros(state_end.n_paths, dtype=np.float64)
                if is_bermudan
                else realized_pricing_model.value_batch(target, state_end.time, state_end)
            )
            position_frames.append(
                _position_frame(
                    time_idx=time_idx + 1,
                    state=state_end,
                    hedge_instruments=hedge_instruments,
                    accounting=accounting,
                    hedge_values=hedge_values_matrix(hedge_instruments, state_end, realized_pricing_model),
                    target_values=target_values,
                    target_settlement_value=target_settlement_value.copy(),
                    target_settlement_applied_mask=exercised.copy() if is_bermudan else np.zeros(state_end.n_paths, dtype=bool),
                    active_mask=active_mask.copy(),
                    exercised=exercised.copy() if is_bermudan else None,
                )
            )

    settlement_state = outer_artifacts.state_batch(end_idx)
    final_hedge_values = hedge_values_matrix(hedge_instruments, settlement_state, realized_pricing_model)
    terminal_wealth_after_target_settlement = portfolio_wealth(
        accounting.cash,
        accounting.positions,
        final_hedge_values,
    )

    exercise_summary = None
    if is_bermudan:
        target_settlement_terminal_value = np.zeros(settlement_state.n_paths, dtype=np.float64)
        for path_idx in np.where(exercised)[0]:
            idx = int(exercise_time_idx[path_idx])
            accrual = settlement_state.cash_numeraire[path_idx] / outer_artifacts.cash_numeraire[path_idx, idx]
            target_settlement_terminal_value[path_idx] = target_settlement_value[path_idx] * accrual
        terminal_wealth_before_target_settlement = (
            terminal_wealth_after_target_settlement + target_settlement_terminal_value
        )
        exercise_times = np.full(settlement_state.n_paths, np.nan, dtype=np.float64)
        valid = exercise_time_idx >= 0
        exercise_times[valid] = times[exercise_time_idx[valid]]
        exercise_summary = pd.DataFrame(
            {
                "path_id": settlement_state.path_indices,
                "exercised": exercised,
                "exercise_time_idx": exercise_time_idx,
                "exercise_time": exercise_times,
                "target_settlement_value": target_settlement_value,
                "policy_target_settlement_value": policy_target_settlement_value,
                "realized_target_settlement_value": target_settlement_value,
                "target_settlement_terminal_value": target_settlement_terminal_value,
            }
        )
    else:
        terminal_wealth_before_target_settlement = portfolio_wealth(
            accounting.cash,
            accounting.positions,
            final_hedge_values,
        )
        target_settlement_value = target.settlement_value_batch(
            target.maturity_time,
            settlement_state,
            realized_pricing_model,
        )
        accounting.cash -= target_settlement_value
        terminal_wealth_after_target_settlement = portfolio_wealth(
            accounting.cash,
            accounting.positions,
            final_hedge_values,
        )
        if logging_level >= 2:
            target_values = target.settlement_value_batch(target.maturity_time, settlement_state, realized_pricing_model)
            position_frames.append(
                _position_frame(
                    time_idx=end_idx,
                    state=settlement_state,
                    hedge_instruments=hedge_instruments,
                    accounting=accounting,
                    hedge_values=final_hedge_values,
                    target_values=target_values,
                    target_settlement_value=target_settlement_value.copy(),
                    target_settlement_applied_mask=np.ones(settlement_state.n_paths, dtype=bool),
                    active_mask=np.zeros(settlement_state.n_paths, dtype=bool),
                )
            )

    hedging_error = terminal_wealth_after_target_settlement
    path_results = pd.DataFrame(
        {
            "path_id": settlement_state.path_indices,
            "target_premium": target_premium,
            "terminal_wealth_before_target_settlement": terminal_wealth_before_target_settlement,
            "target_settlement_value": target_settlement_value,
            "realized_target_settlement_value": target_settlement_value,
            "terminal_wealth_after_target_settlement": terminal_wealth_after_target_settlement,
            "hedging_error": hedging_error,
            "loss": -hedging_error,
            "total_transaction_costs": accounting.total_transaction_costs,
            "n_rebalances": accounting.n_rebalances,
        }
    )
    if is_bermudan:
        path_results["policy_target_settlement_value"] = policy_target_settlement_value
        path_results["exercised"] = exercised
        path_results["exercise_time_idx"] = exercise_time_idx
        exercise_times = np.full(settlement_state.n_paths, np.nan, dtype=np.float64)
        valid = exercise_time_idx >= 0
        exercise_times[valid] = times[exercise_time_idx[valid]]
        path_results["exercise_time"] = exercise_times

    metrics = compute_hedging_metrics(
        hedging_error=hedging_error,
        transaction_costs=accounting.total_transaction_costs,
        n_rebalances=accounting.n_rebalances,
    )

    sparse_trajectory = pd.concat(sparse_frames, ignore_index=True) if sparse_frames else None
    position_trajectory = pd.concat(position_frames, ignore_index=True) if position_frames else None
    exercise_boundary = pd.concat(exercise_boundary_frames, ignore_index=True) if exercise_boundary_frames else None
    strategy_label = str(getattr(strategy, "name", type(strategy).__name__))
    inner_model_label = str(getattr(inner_model, "name", type(inner_model).__name__))
    outer_model_label = str(outer_artifacts.metadata.get("model_name") or outer_artifacts.metadata.get("model") or "outer_model")
    residual_diagnostics = build_residual_diagnostics_frame(
        path_results=path_results,
        exercise_boundary=exercise_boundary,
        strategy_label=strategy_label,
        inner_model_label=inner_model_label,
        outer_model_label=outer_model_label,
    )
    risk_explain = build_risk_explain_frame(
        path_results=path_results,
        residual_diagnostics=residual_diagnostics,
        strategy_label=strategy_label,
        inner_model_label=inner_model_label,
        outer_model_label=outer_model_label,
    )
    strategy_comparison = metrics_comparison_frame({strategy_label: metrics})
    training_tables = strategy.export_training_tables()
    hedge_universe_metadata = strategy.hedge_universe_metadata_frame()
    if hedge_universe_metadata is not None:
        training_tables = dict(training_tables)
        training_tables["hedge_universe_metadata"] = hedge_universe_metadata
    if output_dir is not None:
        save_run_outputs(
            output_dir=output_dir,
            config=config,
            metrics=metrics,
            path_results=path_results,
            sparse_trajectory=sparse_trajectory,
            position_trajectory=position_trajectory,
            exercise_summary=exercise_summary,
            training_diagnostics=training_tables.get("training_diagnostics"),
            portfolio_ladder=training_tables.get("portfolio_ladder"),
            scenario_bundle_metadata=training_tables.get("scenario_bundle_metadata"),
            solver_diagnostics=training_tables.get("solver_diagnostics"),
            residual_diagnostics=residual_diagnostics,
            exercise_boundary=exercise_boundary,
            strategy_comparison=strategy_comparison,
            risk_explain=risk_explain,
            hedge_universe_metadata=training_tables.get("hedge_universe_metadata"),
            semistatic_boundary_weighting_summary=training_tables.get("semistatic_boundary_weighting_summary"),
            semistatic_boundary_weighting_stage_records=training_tables.get(
                "semistatic_boundary_weighting_stage_records"
            ),
            semistatic_instrument_universe_summary=training_tables.get("semistatic_instrument_universe_summary"),
            semistatic_instrument_stage_tables=training_tables.get("semistatic_instrument_stage_tables"),
            semistatic_instrument_stage_summaries=training_tables.get("semistatic_instrument_stage_summaries"),
            save_plots=bool(config.get("outputs", {}).get("save_plots", True)),
        )
    return HedgingRunResult(
        metrics=metrics,
        path_results=path_results,
        sparse_trajectory=sparse_trajectory,
        position_trajectory=position_trajectory,
        exercise_summary=exercise_summary,
        training_diagnostics=training_tables.get("training_diagnostics"),
        portfolio_ladder=training_tables.get("portfolio_ladder"),
        scenario_bundle_metadata=training_tables.get("scenario_bundle_metadata"),
        solver_diagnostics=training_tables.get("solver_diagnostics"),
        residual_diagnostics=residual_diagnostics,
        exercise_boundary=exercise_boundary,
        strategy_comparison=strategy_comparison,
        risk_explain=risk_explain,
    )


def run_assembled_hedging_experiment(
    spec: HedgingExperimentSpec,
    *,
    target_premium_override: np.ndarray | TargetPremiumArtifact | None = None,
    exercise_policy: ExercisePolicyArtifact | None = None,
    realized_pricing_model=None,
) -> HedgingRunResult:
    """Run an experiment assembled by ``simulation.experiment``."""

    return run_hedging_experiment(
        target=spec.target,
        hedge_instruments=spec.hedge_instruments,
        strategy=spec.strategy,
        inner_model=spec.inner_model,
        outer_artifacts=spec.outer_artifacts,
        config=spec.config,
        output_dir=spec.output_dir,
        target_premium_override=target_premium_override,
        exercise_policy=exercise_policy,
        realized_pricing_model=realized_pricing_model,
    )
