"""Simulation, accounting, and experiment orchestration package."""

from rates_hedging.simulation.accounting import AccountingState

__all__ = [
    "AccountingState",
    "HedgingExperimentSpec",
    "StrategyComparisonResult",
    "assemble_hedging_experiment",
    "build_exercise_focused_report",
    "canonical_strategy_configs",
    "run_assembled_hedging_experiment",
    "run_canonical_strategy_comparison",
    "run_hedging_experiment",
    "run_inner_outer_model_comparison",
    "run_strategy_comparison",
]


def __getattr__(name: str) -> object:
    if name in {"HedgingExperimentSpec", "assemble_hedging_experiment"}:
        from rates_hedging.simulation import experiment

        return getattr(experiment, name)
    if name in {"run_assembled_hedging_experiment", "run_hedging_experiment"}:
        from rates_hedging.simulation import runner

        return getattr(runner, name)
    if name in {
        "StrategyComparisonResult",
        "build_exercise_focused_report",
        "canonical_strategy_configs",
        "run_canonical_strategy_comparison",
        "run_inner_outer_model_comparison",
        "run_strategy_comparison",
    }:
        from rates_hedging.simulation import comparison

        return getattr(comparison, name)
    raise AttributeError(name)
