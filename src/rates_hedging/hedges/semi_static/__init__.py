"""Semi-static Bermudan hedge construction and deployment helpers."""

from rates_hedging.hedges.semi_static.deployment import (
    active_ladder_step_index,
    format_instrument_float,
    ladder_positions_for_step,
)
from rates_hedging.hedges.semi_static.diagnostics import (
    SemiStaticFitDiagnostics,
    compute_boundary_weights,
    weight_summary,
    weighted_mse,
)
from rates_hedging.hedges.semi_static.ladder import SemiStaticPortfolioStep
from rates_hedging.hedges.semi_static.training import BermudanTrainingResult

__all__ = [
    "BermudanTrainingResult",
    "PaperSemiStaticBondOptionStrategy",
    "SemiStaticFitDiagnostics",
    "SemiStaticPortfolioStep",
    "active_ladder_step_index",
    "compute_boundary_weights",
    "format_instrument_float",
    "ladder_positions_for_step",
    "train_bermudan_swaption_semi_static",
    "weight_summary",
    "weighted_mse",
]


def __getattr__(name: str) -> object:
    if name in {"PaperSemiStaticBondOptionStrategy", "train_bermudan_swaption_semi_static"}:
        from rates_hedging.hedges.semi_static import paper

        return getattr(paper, name)
    raise AttributeError(name)
