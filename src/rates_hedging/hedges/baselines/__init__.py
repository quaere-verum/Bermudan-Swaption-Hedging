"""Baseline hedge strategies."""

from rates_hedging.hedges.baselines.dynamic_delta import ParallelDeltaHedgeStrategy
from rates_hedging.hedges.baselines.dynamic_delta_vega import DynamicDeltaVegaHedgeStrategy
from rates_hedging.hedges.baselines.no_hedge import NoHedgeStrategy
from rates_hedging.hedges.baselines.static import StaticHedgeStrategy

__all__ = ["DynamicDeltaVegaHedgeStrategy", "NoHedgeStrategy", "ParallelDeltaHedgeStrategy", "StaticHedgeStrategy"]
