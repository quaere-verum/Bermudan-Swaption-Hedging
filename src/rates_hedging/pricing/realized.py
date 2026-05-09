"""Realized outer-path pricing selection."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rates_hedging.core.artifacts import OuterSimulationArtifacts
from rates_hedging.models.outer.realized_pricing import SmbmRealizedPricingModel


def build_realized_pricing_model(
    config: Mapping[str, Any],
    outer_artifacts: OuterSimulationArtifacts,
    inner_model,
):
    """Choose the pricing model used to mark hedge instruments on realized paths."""

    realized_config = config.get("realized_pricing", {})
    enabled = bool(
        realized_config.get(
            "use_outer_market_for_supported_instruments",
            outer_artifacts.model_name == "swap_market_bergomi",
        )
    )
    if not enabled:
        return inner_model
    if outer_artifacts.model_name == "swap_market_bergomi":
        return SmbmRealizedPricingModel(inner_model)
    return inner_model


__all__ = ["SmbmRealizedPricingModel", "build_realized_pricing_model"]
