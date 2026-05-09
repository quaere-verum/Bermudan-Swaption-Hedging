"""Strategy registry for comparable hedge experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from rates_hedging.hedges.baselines.dynamic_delta import ParallelDeltaHedgeStrategy
from rates_hedging.hedges.baselines.dynamic_delta_vega import DynamicDeltaVegaHedgeStrategy
from rates_hedging.hedges.baselines.no_hedge import NoHedgeStrategy
from rates_hedging.hedges.baselines.static import StaticHedgeStrategy
from rates_hedging.hedges.interfaces import HedgeStrategy, StrategyCapabilities
from rates_hedging.hedges.overlays.residual import PaperSemiStaticResidualDeltaStrategy
from rates_hedging.hedges.semi_static.deployment import PaperSemiStaticBondOptionStrategy
from rates_hedging.models.inner.base import BumpSpec


StrategyFactory = Callable[[Mapping[str, Any]], HedgeStrategy]


@dataclass(frozen=True)
class StrategyDefinition:
    """Registry metadata for constructing and comparing hedge strategies."""

    name: str
    category: str
    factory: StrategyFactory
    description: str
    aliases: tuple[str, ...] = ()
    capabilities: StrategyCapabilities | None = None


def _bump_spec(config: Mapping[str, Any]) -> BumpSpec:
    bump_cfg = config.get("bump", {"type": "parallel_zero_rate", "size": 1.0e-4})
    return BumpSpec(kind=bump_cfg.get("type", "parallel_zero_rate"), size=float(bump_cfg.get("size", 1.0e-4)))


def _no_hedge(config: Mapping[str, Any]) -> NoHedgeStrategy:
    del config
    return NoHedgeStrategy()


def _static_hedge(config: Mapping[str, Any]) -> StaticHedgeStrategy:
    return StaticHedgeStrategy(
        mode=config.get("mode", "delta"),
        fixed_weights=config.get("fixed_weights"),
        bump_spec=_bump_spec(config),
    )


def _parallel_delta(config: Mapping[str, Any]) -> ParallelDeltaHedgeStrategy:
    return ParallelDeltaHedgeStrategy(bump_spec=_bump_spec(config))


def _dynamic_delta_vega(config: Mapping[str, Any]) -> DynamicDeltaVegaHedgeStrategy:
    return DynamicDeltaVegaHedgeStrategy(ridge=float(config.get("ridge", 1.0e-12)))


def _semi_static(config: Mapping[str, Any]) -> PaperSemiStaticBondOptionStrategy:
    return PaperSemiStaticBondOptionStrategy(training_config=dict(config.get("training", {})))


def _semi_static_residual_delta(config: Mapping[str, Any]) -> PaperSemiStaticResidualDeltaStrategy:
    return PaperSemiStaticResidualDeltaStrategy(
        training_config=dict(config.get("training", {})),
        bump_spec=_bump_spec(config),
        ridge=float(config.get("ridge", 1.0e-10)),
        exposure_names=config.get("exposure_names"),
    )


_DEFINITIONS: tuple[StrategyDefinition, ...] = (
    StrategyDefinition(
        name="no_hedge",
        category="baseline",
        factory=_no_hedge,
        description="No hedge; keeps only the short target premium and target settlement.",
        capabilities=NoHedgeStrategy().strategy_capabilities(),
    ),
    StrategyDefinition(
        name="static_hedge",
        category="baseline",
        factory=_static_hedge,
        description="One-off static hedge with fixed, price-ratio, or initial delta-fit weights.",
        capabilities=StaticHedgeStrategy().strategy_capabilities(),
    ),
    StrategyDefinition(
        name="parallel_delta_hedge",
        category="baseline",
        factory=_parallel_delta,
        description="Dynamic hedge matching parallel rate delta by bump-and-revalue.",
        aliases=("dynamic_delta_hedge",),
        capabilities=ParallelDeltaHedgeStrategy().strategy_capabilities(),
    ),
    StrategyDefinition(
        name="dynamic_delta_vega_hedge",
        category="baseline",
        factory=_dynamic_delta_vega,
        description="Dynamic hedge matching rate and swaption-vol scenario PnL exposures.",
        aliases=("delta_vega_hedge", "dynamic_delta_vega"),
        capabilities=DynamicDeltaVegaHedgeStrategy().strategy_capabilities(),
    ),
    StrategyDefinition(
        name="paper_semi_static_bond_option",
        category="semi_static",
        factory=_semi_static,
        description="Trained semi-static Bermudan hedge ladder; the central callable hedge benchmark.",
        aliases=("semi_static", "semi_static_bond_option"),
        capabilities=PaperSemiStaticBondOptionStrategy().strategy_capabilities(),
    ),
    StrategyDefinition(
        name="paper_semi_static_residual_delta",
        category="overlay",
        factory=_semi_static_residual_delta,
        description="Semi-static hedge ladder plus dynamic residual rate overlay.",
        aliases=("semi_static_residual_delta",),
        capabilities=PaperSemiStaticResidualDeltaStrategy().strategy_capabilities(),
    ),
)

_BY_NAME: dict[str, StrategyDefinition] = {}
for definition in _DEFINITIONS:
    _BY_NAME[definition.name] = definition
    for alias in definition.aliases:
        _BY_NAME[alias] = definition


def available_strategy_names() -> tuple[str, ...]:
    """Return canonical strategy names in comparison order."""

    return tuple(definition.name for definition in _DEFINITIONS)


def strategy_definition(name: str) -> StrategyDefinition:
    """Return registry metadata for a canonical name or alias."""

    try:
        return _BY_NAME[name]
    except KeyError as exc:
        supported = ", ".join(available_strategy_names())
        raise ValueError(f"Unsupported strategy: {name!r}. Supported strategies: {supported}") from exc


def strategy_catalog() -> list[dict[str, Any]]:
    """Return strategy metadata for reports and docs."""

    rows = []
    for definition in _DEFINITIONS:
        capabilities = definition.capabilities
        rows.append(
            {
                "name": definition.name,
                "category": definition.category,
                "description": definition.description,
                "aliases": list(definition.aliases),
                "requires_training": False if capabilities is None else capabilities.requires_training,
                "generates_hedge_instruments": False
                if capabilities is None
                else capabilities.generates_hedge_instruments,
                "uses_dynamic_rebalancing": False if capabilities is None else capabilities.uses_dynamic_rebalancing,
                "uses_residual_overlay": False if capabilities is None else capabilities.uses_residual_overlay,
                "exposure_families": [] if capabilities is None else list(capabilities.exposure_families),
                "diagnostics_tables": [] if capabilities is None else list(capabilities.diagnostics_tables),
            }
        )
    return rows


def build_strategy(config: Mapping[str, Any]) -> HedgeStrategy:
    """Build a hedge strategy from config using the shared registry."""

    return strategy_definition(str(config["name"])).factory(config)


__all__ = [
    "StrategyDefinition",
    "available_strategy_names",
    "build_strategy",
    "strategy_catalog",
    "strategy_definition",
]
