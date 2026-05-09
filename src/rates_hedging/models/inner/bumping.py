from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Mapping

import numpy as np
import pandas as pd

from rates_hedging.core.market_state import MarketScenarioBatch, MarketStateBatch
from rates_hedging.core.swaption_cube import BucketedNormalVolScenarioCube, ConstantNormalSwaptionCube

if TYPE_CHECKING:
    from rates_hedging.models.inner.base import InnerPricingModel


@dataclass(frozen=True)
class BumpSpec:
    kind: str = "parallel_zero_rate"
    size: float = 1.0e-4


@dataclass(frozen=True)
class RateShockSpec:
    name: str
    kind: Literal["parallel_zero_rate", "key_rate_zero_rate"]
    size: float
    direction: Literal["up", "down"]
    node_time: float | None = None


@dataclass(frozen=True)
class VolShockSpec:
    name: str
    kind: Literal["swaption_bucket_normal_vol"]
    size: float
    direction: Literal["up", "down"]
    expiry: float
    tenor: float


@dataclass(frozen=True)
class ScenarioPairDefinition:
    family: str
    name: str
    kind: str
    coordinate: float | tuple[float, float] | None
    up_index: int
    down_index: int
    size: float


@dataclass(frozen=True)
class ScenarioExposureSet:
    """Scenario sensitivities together with their PnL-scaled form."""

    names: tuple[str, ...]
    raw_exposures: np.ndarray
    pnl_exposures: np.ndarray
    bump_sizes: np.ndarray


@dataclass(frozen=True)
class ScenarioBundleSpec:
    rate_shocks: tuple[RateShockSpec, ...]
    vol_shocks: tuple[VolShockSpec, ...]
    reuse_random_streams: bool
    simulation_paths_per_scenario: int

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
        *,
        curve_node_times: np.ndarray,
    ) -> "ScenarioBundleSpec":
        cfg = normalize_bumping_config(config, curve_node_times=curve_node_times)
        rate_shocks: list[RateShockSpec] = []
        parallel_size = float(cfg["rate_shocks"]["parallel"]["size"])
        rate_shocks.extend(
            [
                RateShockSpec(
                    name="parallel_zero_rate",
                    kind="parallel_zero_rate",
                    size=parallel_size,
                    direction="up",
                ),
                RateShockSpec(
                    name="parallel_zero_rate",
                    kind="parallel_zero_rate",
                    size=parallel_size,
                    direction="down",
                ),
            ]
        )

        key_rate_cfg = cfg["rate_shocks"]["key_rate"]
        key_size = float(key_rate_cfg["size"])
        key_rate_nodes = key_rate_cfg["nodes"]
        if key_rate_nodes is None:
            key_rate_nodes = [float(node) for node in curve_node_times]
        for node_time in key_rate_nodes:
            node_label = str(float(node_time)).replace(".", "p")
            rate_shocks.extend(
                [
                    RateShockSpec(
                        name=f"key_rate_{node_label}",
                        kind="key_rate_zero_rate",
                        size=key_size,
                        direction="up",
                        node_time=float(node_time),
                    ),
                    RateShockSpec(
                        name=f"key_rate_{node_label}",
                        kind="key_rate_zero_rate",
                        size=key_size,
                        direction="down",
                        node_time=float(node_time),
                    ),
                ]
            )

        vol_shocks: list[VolShockSpec] = []
        for bucket in cfg["vol_shocks"]["buckets"]:
            bucket_name = f"vol_{float(bucket['expiry']):g}x{float(bucket['tenor']):g}".replace(".", "p")
            vol_shocks.extend(
                [
                    VolShockSpec(
                        name=bucket_name,
                        kind="swaption_bucket_normal_vol",
                        size=float(bucket["size"]),
                        direction="up",
                        expiry=float(bucket["expiry"]),
                        tenor=float(bucket["tenor"]),
                    ),
                    VolShockSpec(
                        name=bucket_name,
                        kind="swaption_bucket_normal_vol",
                        size=float(bucket["size"]),
                        direction="down",
                        expiry=float(bucket["expiry"]),
                        tenor=float(bucket["tenor"]),
                    ),
                ]
            )

        return cls(
            rate_shocks=tuple(rate_shocks),
            vol_shocks=tuple(vol_shocks),
            reuse_random_streams=bool(cfg["reuse_random_streams"]),
            simulation_paths_per_scenario=int(cfg["simulation_paths_per_scenario"]),
        )


@dataclass(frozen=True)
class ScenarioGroup:
    family: str
    state: MarketScenarioBatch
    pairs: tuple[ScenarioPairDefinition, ...]
    reuse_random_streams: bool

    @property
    def n_scenarios(self) -> int:
        return self.state.n_scenarios

    def metadata_frame(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for pair in self.pairs:
            rows.append(
                {
                    "family": pair.family,
                    "pair_name": pair.name,
                    "kind": pair.kind,
                    "coordinate": json.dumps(pair.coordinate),
                    "size": pair.size,
                    "up_index": pair.up_index,
                    "down_index": pair.down_index,
                    "scenario_count": self.n_scenarios,
                    "reuse_random_streams": self.reuse_random_streams,
                }
            )
        return pd.DataFrame(rows)


@dataclass(frozen=True)
class ScenarioBundle:
    base: MarketStateBatch
    rate_group: ScenarioGroup | None
    vol_group: ScenarioGroup | None

    def metadata_frame(self) -> pd.DataFrame:
        frames = []
        if self.rate_group is not None:
            frames.append(self.rate_group.metadata_frame())
        if self.vol_group is not None:
            frames.append(self.vol_group.metadata_frame())
        if not frames:
            return pd.DataFrame(
                columns=[
                    "family",
                    "pair_name",
                    "kind",
                    "coordinate",
                    "size",
                    "up_index",
                    "down_index",
                    "scenario_count",
                    "reuse_random_streams",
                ]
            )
        return pd.concat(frames, ignore_index=True)


class CalibratedInnerMarket:
    """Model/state-specific reusable calibrated market."""

    def __init__(self, model: "InnerPricingModel", state: MarketStateBatch) -> None:
        self.model = model
        self.state = state

    def build_scenario_bundle(
        self,
        bumping_config: Mapping[str, Any] | None = None,
        families: tuple[str, ...] | None = None,
    ) -> ScenarioBundle:
        spec = ScenarioBundleSpec.from_config(
            bumping_config if bumping_config is not None else self.model.bumping_config,
            curve_node_times=self.state.curve_node_times,
        )
        requested = {"rates", "vols"} if families is None else set(families)
        return ScenarioBundle(
            base=self.state,
            rate_group=self._build_rate_group(spec) if "rates" in requested else None,
            vol_group=self._build_vol_group(spec) if "vols" in requested else None,
        )

    def _build_rate_group(self, spec: ScenarioBundleSpec) -> ScenarioGroup:
        scenario_names = ["base"]
        scenario_metadata: list[dict[str, Any]] = [{"family": "rates", "scenario": "base", "kind": "base"}]
        zero_rate_scenarios = [self.state.zero_rates]
        calibration_zero_rate_scenarios = [self.state.resolved_calibration_zero_rates]
        factor_scenarios = [] if self.state.factor_values is None else [self.state.factor_values]
        pairs: list[ScenarioPairDefinition] = []

        by_name: dict[str, dict[str, int]] = {}
        for shock in spec.rate_shocks:
            scenario_names.append(f"{shock.name}_{shock.direction}")
            scenario_metadata.append(
                {
                    "family": "rates",
                    "scenario": f"{shock.name}_{shock.direction}",
                    "kind": shock.kind,
                    "direction": shock.direction,
                    "node_time": shock.node_time,
                    "size": shock.size,
                }
            )
            shifted_zero_rates, shifted_calibration_zero_rates, shifted_factors = self._rate_shock_state_arrays(shock)
            zero_rate_scenarios.append(shifted_zero_rates)
            calibration_zero_rate_scenarios.append(shifted_calibration_zero_rates)
            if shifted_factors is not None:
                factor_scenarios.append(shifted_factors)
            pair_slot = by_name.setdefault(
                shock.name,
                {
                    "kind": shock.kind,
                    "coordinate": shock.node_time,
                    "size": shock.size,
                },
            )
            pair_slot[shock.direction] = len(scenario_names) - 1

        for name, pair_info in by_name.items():
            pairs.append(
                ScenarioPairDefinition(
                    family="rates",
                    name=name,
                    kind=str(pair_info["kind"]),
                    coordinate=pair_info["coordinate"],
                    up_index=int(pair_info["up"]),
                    down_index=int(pair_info["down"]),
                    size=float(pair_info["size"]),
                )
            )

        cash_numeraire = np.broadcast_to(self.state.cash_numeraire[None, :], (len(scenario_names), self.state.n_paths)).copy()
        state = MarketScenarioBatch(
            time=self.state.time,
            path_indices=self.state.path_indices,
            curve_node_times=self.state.curve_node_times,
            zero_rates=np.stack(zero_rate_scenarios, axis=0),
            cash_numeraire=cash_numeraire,
            calibration_curve_node_times=self.state.resolved_calibration_curve_node_times,
            calibration_zero_rates=np.stack(calibration_zero_rate_scenarios, axis=0),
            factor_values=None if not factor_scenarios else np.stack(factor_scenarios, axis=0),
            model_name=self.state.model_name,
            model_params=self.state.model_params,
            swaption_cube=self.state.swaption_cube,
            scenario_family="rates",
            scenario_names=tuple(scenario_names),
            scenario_metadata=tuple(scenario_metadata),
            coterminal_swap_rates=(
                None
                if self.state.coterminal_swap_rates is None
                else np.broadcast_to(
                    self.state.coterminal_swap_rates[None, :, :],
                    (len(scenario_names),) + self.state.coterminal_swap_rates.shape,
                ).copy()
            ),
            adapter_coterminal_swap_rates=(
                None
                if self.state.adapter_coterminal_swap_rates is None
                else np.broadcast_to(
                    self.state.adapter_coterminal_swap_rates[None, :, :],
                    (len(scenario_names),) + self.state.adapter_coterminal_swap_rates.shape,
                ).copy()
            ),
            bergomi_variances=(
                None
                if self.state.bergomi_variances is None
                else np.broadcast_to(
                    self.state.bergomi_variances[None, :, :],
                    (len(scenario_names),) + self.state.bergomi_variances.shape,
                ).copy()
            ),
            funding_discount_to_terminal=np.broadcast_to(
                np.asarray(self.state.funding_discount_to_terminal, dtype=np.float64)[None, :],
                (len(scenario_names), self.state.n_paths),
            ).copy()
            if self.state.funding_discount_to_terminal is not None
            else None,
        )
        return ScenarioGroup(
            family="rates",
            state=state,
            pairs=tuple(pairs),
            reuse_random_streams=spec.reuse_random_streams,
        )

    def _rate_shock_state_arrays(
        self,
        shock: RateShockSpec,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        shifted_zero_rates = np.array(self.state.zero_rates, copy=True)
        shifted_calibration_zero_rates = np.array(self.state.resolved_calibration_zero_rates, copy=True)
        direction = shock.size if shock.direction == "up" else -shock.size

        if shock.kind == "parallel_zero_rate":
            shifted_zero_rates += direction
            shifted_calibration_zero_rates += direction
        else:
            observed_node_index = _node_index(self.state.curve_node_times, float(shock.node_time))
            calibration_node_index = _node_index(
                self.state.resolved_calibration_curve_node_times,
                float(shock.node_time),
            )
            shifted_zero_rates[:, observed_node_index] += direction
            shifted_calibration_zero_rates[:, calibration_node_index] += direction

        shifted_factors = None
        if self.state.factor_values is not None:
            shifted_factors = np.array(self.state.factor_values, copy=True)
        return shifted_zero_rates, shifted_calibration_zero_rates, shifted_factors

    def _build_vol_group(self, spec: ScenarioBundleSpec) -> ScenarioGroup | None:
        if self.state.swaption_cube is None or not spec.vol_shocks:
            return None
        if not isinstance(self.state.swaption_cube, ConstantNormalSwaptionCube):
            raise ValueError("Scenario vol shocks currently support ConstantNormalSwaptionCube only.")

        scenario_names = ["base"]
        scenario_metadata: list[dict[str, Any]] = [{"family": "vols", "scenario": "base", "kind": "base"}]
        scenario_bucket_keys: list[tuple[float, float] | None] = [None]
        scenario_shocks = [0.0]
        pairs: list[ScenarioPairDefinition] = []
        by_name: dict[str, dict[str, Any]] = {}

        for shock in spec.vol_shocks:
            scenario_names.append(f"{shock.name}_{shock.direction}")
            scenario_metadata.append(
                {
                    "family": "vols",
                    "scenario": f"{shock.name}_{shock.direction}",
                    "kind": shock.kind,
                    "direction": shock.direction,
                    "expiry": shock.expiry,
                    "tenor": shock.tenor,
                    "size": shock.size,
                }
            )
            scenario_bucket_keys.append((shock.expiry, shock.tenor))
            scenario_shocks.append(shock.size if shock.direction == "up" else -shock.size)
            pair_slot = by_name.setdefault(
                shock.name,
                {
                    "kind": shock.kind,
                    "coordinate": (shock.expiry, shock.tenor),
                    "size": shock.size,
                },
            )
            pair_slot[shock.direction] = len(scenario_names) - 1

        for name, pair_info in by_name.items():
            pairs.append(
                ScenarioPairDefinition(
                    family="vols",
                    name=name,
                    kind=str(pair_info["kind"]),
                    coordinate=pair_info["coordinate"],
                    up_index=int(pair_info["up"]),
                    down_index=int(pair_info["down"]),
                    size=float(pair_info["size"]),
                )
            )

        cube = BucketedNormalVolScenarioCube(
            base_cube=self.state.swaption_cube,
            scenario_bucket_keys=tuple(scenario_bucket_keys),
            scenario_shocks=np.asarray(scenario_shocks, dtype=np.float64),
        )
        n_scenarios = len(scenario_names)
        cash_numeraire = np.broadcast_to(self.state.cash_numeraire[None, :], (n_scenarios, self.state.n_paths)).copy()
        zero_rates = np.broadcast_to(self.state.zero_rates[None, :, :], (n_scenarios,) + self.state.zero_rates.shape).copy()
        factor_values = None
        if self.state.factor_values is not None:
            factor_values = np.broadcast_to(
                self.state.factor_values[None, :, :],
                (n_scenarios,) + self.state.factor_values.shape,
            ).copy()
        state = MarketScenarioBatch(
            time=self.state.time,
            path_indices=self.state.path_indices,
            curve_node_times=self.state.curve_node_times,
            zero_rates=zero_rates,
            cash_numeraire=cash_numeraire,
            calibration_curve_node_times=self.state.resolved_calibration_curve_node_times,
            calibration_zero_rates=np.broadcast_to(
                self.state.resolved_calibration_zero_rates[None, :, :],
                (n_scenarios,) + self.state.resolved_calibration_zero_rates.shape,
            ).copy(),
            factor_values=factor_values,
            model_name=self.state.model_name,
            model_params=self.state.model_params,
            swaption_cube=cube,
            scenario_family="vols",
            scenario_names=tuple(scenario_names),
            scenario_metadata=tuple(scenario_metadata),
            coterminal_swap_rates=(
                None
                if self.state.coterminal_swap_rates is None
                else np.broadcast_to(
                    self.state.coterminal_swap_rates[None, :, :],
                    (n_scenarios,) + self.state.coterminal_swap_rates.shape,
                ).copy()
            ),
            adapter_coterminal_swap_rates=(
                None
                if self.state.adapter_coterminal_swap_rates is None
                else np.broadcast_to(
                    self.state.adapter_coterminal_swap_rates[None, :, :],
                    (n_scenarios,) + self.state.adapter_coterminal_swap_rates.shape,
                ).copy()
            ),
            bergomi_variances=(
                None
                if self.state.bergomi_variances is None
                else np.broadcast_to(
                    self.state.bergomi_variances[None, :, :],
                    (n_scenarios,) + self.state.bergomi_variances.shape,
                ).copy()
            ),
            funding_discount_to_terminal=np.broadcast_to(
                np.asarray(self.state.funding_discount_to_terminal, dtype=np.float64)[None, :],
                (n_scenarios, self.state.n_paths),
            ).copy()
            if self.state.funding_discount_to_terminal is not None
            else None,
        )
        return ScenarioGroup(
            family="vols",
            state=state,
            pairs=tuple(pairs),
            reuse_random_streams=spec.reuse_random_streams,
        )


def normalize_bumping_config(
    config: Mapping[str, Any] | None,
    *,
    curve_node_times: np.ndarray | None = None,
) -> dict[str, Any]:
    cfg = dict(config or {})
    key_rate_nodes = cfg.get("rate_shocks", {}).get("key_rate", {}).get("nodes", "__missing__")
    if key_rate_nodes == "__missing__":
        key_rate_nodes = None if curve_node_times is None else [float(node) for node in curve_node_times]
    parallel_size = float(cfg.get("rate_shocks", {}).get("parallel", {}).get("size", 1.0e-4))
    key_rate_size = float(cfg.get("rate_shocks", {}).get("key_rate", {}).get("size", parallel_size))
    return {
        "reuse_random_streams": bool(cfg.get("reuse_random_streams", True)),
        "simulation_paths_per_scenario": int(cfg.get("simulation_paths_per_scenario", 0)),
        "rate_shocks": {
            "parallel": {"size": parallel_size},
            "key_rate": {
                "nodes": None if key_rate_nodes is None else [float(node) for node in key_rate_nodes],
                "size": key_rate_size,
            },
        },
        "vol_shocks": {
            "buckets": [
                {
                    "expiry": float(bucket["expiry"]),
                    "tenor": float(bucket["tenor"]),
                    "size": float(bucket["size"]),
                }
                for bucket in cfg.get("vol_shocks", {}).get("buckets", [])
            ]
        },
    }


def finite_difference_exposures(
    values: np.ndarray,
    scenario_group: ScenarioGroup,
) -> tuple[list[str], np.ndarray]:
    """Convert vectorized scenario valuations into central-difference exposures."""

    values_array = np.asarray(values, dtype=np.float64)
    if values_array.shape[0] != scenario_group.n_scenarios:
        raise ValueError(
            f"Scenario values first dimension {values_array.shape[0]} does not match "
            f"{scenario_group.n_scenarios} scenarios."
        )
    exposures = []
    names = []
    for pair in scenario_group.pairs:
        exposure = (values_array[pair.up_index] - values_array[pair.down_index]) / (2.0 * pair.size)
        exposures.append(exposure)
        names.append(pair.name)
    if not exposures:
        return [], np.zeros(values_array.shape[1:] + (0,), dtype=np.float64)
    stacked = np.stack(exposures, axis=-1)
    return names, stacked


def scenario_exposure_set(
    values: np.ndarray,
    scenario_group: ScenarioGroup,
) -> ScenarioExposureSet:
    """Return raw and PnL-scaled scenario exposures.

    The raw exposures are central finite differences. The PnL-scaled exposures
    multiply each exposure family by its configured bump size so that the
    resulting columns are expressed in dollar PnL units.
    """

    names, raw_exposures = finite_difference_exposures(values, scenario_group)
    if not names:
        bump_sizes = np.zeros(0, dtype=np.float64)
        return ScenarioExposureSet(
            names=tuple(),
            raw_exposures=raw_exposures,
            pnl_exposures=raw_exposures,
            bump_sizes=bump_sizes,
        )

    bump_sizes = np.asarray([pair.size for pair in scenario_group.pairs], dtype=np.float64)
    reshape = (1,) * (raw_exposures.ndim - 1) + (bump_sizes.shape[0],)
    pnl_exposures = raw_exposures * bump_sizes.reshape(reshape)
    return ScenarioExposureSet(
        names=tuple(names),
        raw_exposures=raw_exposures,
        pnl_exposures=pnl_exposures,
        bump_sizes=bump_sizes,
    )


def exposure_by_name(
    values: np.ndarray,
    scenario_group: ScenarioGroup,
    exposure_name: str,
) -> np.ndarray:
    """Return a single exposure vector selected by pair name."""

    names, exposures = finite_difference_exposures(values, scenario_group)
    if exposure_name not in names:
        raise KeyError(f"Exposure {exposure_name!r} is not present in scenario group {scenario_group.family!r}.")
    return exposures[..., names.index(exposure_name)]


def _node_index(curve_node_times: np.ndarray, node_time: float) -> int:
    matches = np.where(np.isclose(curve_node_times, node_time, atol=1.0e-10))[0]
    if matches.size == 0:
        raise ValueError(f"Key-rate node {node_time} is not present on the curve grid.")
    return int(matches[0])
