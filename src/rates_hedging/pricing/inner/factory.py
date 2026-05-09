"""Factories for inner pricing models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from rates_hedging.models.inner.bachelier import BachelierSwaptionCubePricingModel
from rates_hedging.models.inner.deterministic_curve import DeterministicCurvePricingModel
from rates_hedging.models.inner.hull_white_1f import HullWhite1FInnerModel


def build_inner_model(config: Mapping[str, Any]):
    """Build an inner pricing model from a plain experiment config."""

    name = config["name"]
    priority = tuple(config.get("pricing_priority", ("analytical", "tree", "monte_carlo")))
    allow_mc = bool(config.get("allow_monte_carlo_fallback", False))
    if name == "deterministic_curve":
        return DeterministicCurvePricingModel(
            pricing_priority=priority,
            allow_monte_carlo_fallback=allow_mc,
            bumping_config=config.get("bumping"),
        )
    if name == "bachelier_swaption_cube":
        return BachelierSwaptionCubePricingModel(
            pricing_priority=priority,
            allow_monte_carlo_fallback=allow_mc,
            bumping_config=config.get("bumping"),
        )
    if name == "hull_white_1f":
        return HullWhite1FInnerModel(
            mean_reversion=float(config["mean_reversion"]),
            volatility=float(config["volatility"]),
            initial_curve_node_times=np.asarray(config["initial_curve_node_times"], dtype=np.float64),
            initial_zero_rates=np.asarray(config["initial_zero_rates"], dtype=np.float64),
            pricing_priority=priority,
            allow_monte_carlo_fallback=allow_mc,
            bumping_config=config.get("bumping"),
            tree_config=config.get("tree"),
        )
    raise ValueError(f"Unsupported inner model: {name}")


__all__ = ["build_inner_model"]
