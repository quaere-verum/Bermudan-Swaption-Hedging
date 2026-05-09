"""Dynamic overlays for semi-static hedge residuals."""

from rates_hedging.hedges.overlays.exposure_solver import solve_scaled_ridge_least_squares
from rates_hedging.hedges.overlays.residual import PaperSemiStaticResidualDeltaStrategy

__all__ = ["PaperSemiStaticResidualDeltaStrategy", "solve_scaled_ridge_least_squares"]
