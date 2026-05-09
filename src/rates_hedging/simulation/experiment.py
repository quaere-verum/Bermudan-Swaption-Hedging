"""Experiment assembly helpers.

This module owns config-to-object construction so the simulation loop can stay
focused on path evolution, accounting, exercise, and persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from rates_hedging.accounting.transaction_costs import ProportionalTransactionCostModel
from rates_hedging.core.artifacts import OuterSimulationArtifacts
from rates_hedging.hedges.registry import build_strategy
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.instruments.bond import ZeroCouponBond, ZeroCouponBondOption
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.instruments.swaption import EuropeanSwaption
from rates_hedging.models.outer.deterministic_curve import DeterministicCurveOuterModel
from rates_hedging.models.outer.gaussian_curve import SimpleGaussianCurveOuterModel
from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel
from rates_hedging.models.outer.swap_market_bergomi import SwapMarketBergomiOuterModel
from rates_hedging.pricing.inner.factory import build_inner_model
from rates_hedging.pricing.realized import build_realized_pricing_model


@dataclass(frozen=True)
class HedgingExperimentSpec:
    """Assembled objects needed by a hedging run."""

    target: object
    hedge_instruments: list[object]
    strategy: object
    inner_model: object
    outer_artifacts: OuterSimulationArtifacts
    config: Mapping[str, Any]
    output_dir: Path | None = None


def build_instrument(config: Mapping[str, Any]):
    """Build a supported product specification from config."""

    instrument_type = config["type"]
    if instrument_type == "vanilla_swap":
        return VanillaSwap(
            instrument_id=config["instrument_id"],
            effective_time=float(config["effective_time"]),
            maturity_time=float(config["maturity_time"]),
            fixed_rate=float(config["fixed_rate"]),
            notional=float(config["notional"]),
            payment_frequency=float(config["payment_frequency"]),
            payer=bool(config["payer"]),
        )
    if instrument_type == "european_swaption":
        return EuropeanSwaption(
            instrument_id=config["instrument_id"],
            expiry_time=float(config["expiry_time"]),
            underlying_swap=build_instrument(config["underlying_swap"]),
            option_type=config["option_type"],
            settlement=config.get("settlement", "cash"),
        )
    if instrument_type == "bermudan_swaption":
        return BermudanSwaption(
            instrument_id=config["instrument_id"],
            exercise_times=np.asarray(config["exercise_times"], dtype=np.float64),
            underlying_swap=build_instrument(config["underlying_swap"]),
            option_type=config["option_type"],
        )
    if instrument_type == "zero_coupon_bond":
        return ZeroCouponBond(
            instrument_id=config["instrument_id"],
            maturity_time=float(config["maturity_time"]),
            notional=float(config.get("notional", 1.0)),
        )
    if instrument_type == "zero_coupon_bond_option":
        return ZeroCouponBondOption(
            instrument_id=config["instrument_id"],
            expiry_time=float(config["expiry_time"]),
            bond_maturity_time=float(config["bond_maturity_time"]),
            strike=float(config["strike"]),
            option_type=config["option_type"],
            notional=float(config.get("notional", 1.0)),
        )
    raise ValueError(f"Unsupported instrument type: {instrument_type}")


def build_hedge_instruments(config: Mapping[str, Any]) -> list[object]:
    """Build configured hedge instruments from an experiment config."""

    return [build_instrument(item) for item in config.get("hedge_instruments", [])]


def build_outer_model(config: Mapping[str, Any]):
    """Build an outer simulation model from config."""

    name = config["name"]
    if name == "deterministic_curve":
        return DeterministicCurveOuterModel()
    if name == "simple_gaussian_curve":
        return SimpleGaussianCurveOuterModel()
    if name == "hull_white_1f":
        return HullWhite1FOuterModel()
    if name == "swap_market_bergomi":
        return SwapMarketBergomiOuterModel()
    raise ValueError(f"Unsupported outer model: {name}")


def prepare_outer_artifacts(
    *,
    outer_model_config: Mapping[str, Any],
    artifact_dir: Path,
    mode: str = "load_or_generate",
) -> OuterSimulationArtifacts:
    """Generate or load reusable outer artifacts for fair comparisons."""

    return build_outer_model(outer_model_config).generate_artifacts(
        outer_model_config,
        artifact_dir,
        mode=mode,
    )


def build_transaction_cost_model(config: Mapping[str, Any]) -> ProportionalTransactionCostModel:
    """Build the transaction cost model used by centralized accounting."""

    tc_config = config.get("transaction_cost", {"type": "proportional", "rate": 0.0})
    if tc_config.get("type") != "proportional":
        raise ValueError(f"Unsupported transaction cost model: {tc_config!r}")
    return ProportionalTransactionCostModel(rate=float(tc_config.get("rate", 0.0)))


def assemble_hedging_experiment(
    *,
    config: Mapping[str, Any],
    outer_artifacts: OuterSimulationArtifacts,
    output_dir: Path | None = None,
) -> HedgingExperimentSpec:
    """Assemble a complete hedging experiment from config and shared outer artifacts."""

    return HedgingExperimentSpec(
        target=build_instrument(config["target"]),
        hedge_instruments=build_hedge_instruments(config),
        strategy=build_strategy(config["strategy"]),
        inner_model=build_inner_model(config["inner_model"]),
        outer_artifacts=outer_artifacts,
        config=config,
        output_dir=output_dir,
    )

__all__ = [
    "build_inner_model",
    "build_hedge_instruments",
    "build_instrument",
    "build_outer_model",
    "build_realized_pricing_model",
    "build_strategy",
    "build_transaction_cost_model",
    "prepare_outer_artifacts",
    "assemble_hedging_experiment",
    "HedgingExperimentSpec",
]
