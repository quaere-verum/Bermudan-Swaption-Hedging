from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from rates_hedging.core.artifacts import (
    OuterSimulationArtifacts,
    artifact_metadata,
    ensure_compatible_artifacts,
    load_artifacts,
    make_config_hash,
    save_artifacts,
)
import numpy as np

from rates_hedging.core.swaption_cube import ConstantNormalSwaptionCube, GridNormalSwaptionCube, NormalVolCube


class OuterSimulationModel:
    """Base class for outer models generating reusable artifacts."""

    name = "outer_base"

    def generate_paths(
        self,
        config: Mapping[str, Any],
    ) -> tuple:
        raise NotImplementedError

    def generate_artifacts(
        self,
        config: Mapping[str, Any],
        output_dir: Path,
        *,
        mode: str = "load_or_generate",
    ) -> OuterSimulationArtifacts:
        config_hash = make_config_hash(config)
        existing = ensure_compatible_artifacts(output_dir, config_hash, mode=mode)
        if existing is not None:
            return existing

        generated = self.generate_paths(config)
        if len(generated) == 5:
            (
                times,
                curve_node_times,
                zero_rate_paths,
                cash_numeraire,
                swaption_cube,
            ) = generated
            factor_paths = None
            model_name = self.name
            model_params = None
            coterminal_swap_rate_paths = None
            raw_coterminal_swap_rate_paths = None
            adapter_coterminal_swap_rate_paths = None
            bergomi_variance_paths = None
            funding_discount_to_terminal = None
            projection_diagnostics = None
        elif len(generated) == 8:
            (
                times,
                curve_node_times,
                zero_rate_paths,
                cash_numeraire,
                swaption_cube,
                factor_paths,
                model_name,
                model_params,
            ) = generated
            coterminal_swap_rate_paths = None
            raw_coterminal_swap_rate_paths = None
            adapter_coterminal_swap_rate_paths = None
            bergomi_variance_paths = None
            funding_discount_to_terminal = None
            projection_diagnostics = None
        elif len(generated) in (11, 13, 14):
            (
                times,
                curve_node_times,
                zero_rate_paths,
                cash_numeraire,
                swaption_cube,
                factor_paths,
                model_name,
                model_params,
                coterminal_swap_rate_paths,
                bergomi_variance_paths,
                funding_discount_to_terminal,
                *extra_payload,
            ) = generated
            adapter_coterminal_swap_rate_paths = None
            if len(extra_payload) == 2:
                raw_coterminal_swap_rate_paths = extra_payload[0]
                projection_diagnostics = extra_payload[1]
            elif len(extra_payload) == 3:
                raw_coterminal_swap_rate_paths = extra_payload[0]
                adapter_coterminal_swap_rate_paths = extra_payload[1]
                projection_diagnostics = extra_payload[2]
            else:
                raw_coterminal_swap_rate_paths = None
                projection_diagnostics = None
        else:
            raise ValueError(f"Unsupported outer path payload with {len(generated)} entries.")
        metadata = artifact_metadata(
            model_name=model_name,
            scenario_id=str(config.get("scenario_id", "base_case")),
            config_hash=config_hash,
            seed=config.get("seed"),
        )
        return save_artifacts(
            output_dir,
            times=times,
            curve_node_times=curve_node_times,
            zero_rate_paths=zero_rate_paths,
            cash_numeraire=cash_numeraire,
            metadata=metadata,
            factor_paths=factor_paths,
            model_name=model_name,
            model_params=model_params,
            swaption_cube=swaption_cube,
            coterminal_swap_rate_paths=coterminal_swap_rate_paths,
            raw_coterminal_swap_rate_paths=raw_coterminal_swap_rate_paths,
            adapter_coterminal_swap_rate_paths=adapter_coterminal_swap_rate_paths,
            bergomi_variance_paths=bergomi_variance_paths,
            funding_discount_to_terminal=funding_discount_to_terminal,
            projection_diagnostics=projection_diagnostics,
        )

    def load_artifacts(self, artifact_dir: Path) -> OuterSimulationArtifacts:
        return load_artifacts(artifact_dir)

    @staticmethod
    def curve_from_config(config: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract the calibration curve from either top-level config or market_data.

        Accepted forms:
        - `curve_node_times` plus `initial_zero_rates`
        - `market_data.curve.node_times` plus `market_data.curve.zero_rates`
        """

        market_data = config.get("market_data", {})
        curve_config = market_data.get("curve", {}) if isinstance(market_data, Mapping) else {}
        node_times = curve_config.get("node_times", config.get("curve_node_times"))
        zero_rates = curve_config.get("zero_rates", config.get("initial_zero_rates"))
        if node_times is None or zero_rates is None:
            raise ValueError("Outer model config requires a calibration curve.")
        node_array = np.asarray(node_times, dtype=np.float64)
        zero_array = np.asarray(zero_rates, dtype=np.float64)
        if node_array.ndim != 1 or zero_array.ndim != 1 or node_array.shape != zero_array.shape:
            raise ValueError("Calibration curve node_times and zero_rates must be one-dimensional arrays of equal length.")
        return node_array, zero_array

    @staticmethod
    def cube_from_config(config: Mapping[str, Any]) -> NormalVolCube | None:
        market_data = config.get("market_data", {})
        cube_config = None
        if isinstance(market_data, Mapping):
            cube_config = market_data.get("swaption_surface")
        if cube_config is None:
            cube_config = config.get("swaption_surface", config.get("swaption_cube"))
        if not cube_config:
            return None
        if cube_config.get("type") == "constant_normal":
            return ConstantNormalSwaptionCube(normal_vol=float(cube_config["normal_vol"]))
        if cube_config.get("type") in {"grid_normal", "normal_vol_surface"}:
            return GridNormalSwaptionCube(
                expiries=np.asarray(cube_config["expiries"], dtype=np.float64),
                tenors=np.asarray(cube_config["tenors"], dtype=np.float64),
                normal_vols=np.asarray(cube_config["normal_vols"], dtype=np.float64),
            )
        raise ValueError(f"Unsupported swaption cube config: {cube_config!r}")

    @staticmethod
    def representative_normal_vol(cube: NormalVolCube | None, *, fallback: float) -> float:
        """Return a deterministic scalar normal vol for simple outer calibration."""

        if cube is None:
            return float(fallback)
        if isinstance(cube, ConstantNormalSwaptionCube):
            return float(cube.normal_vol)
        if isinstance(cube, GridNormalSwaptionCube):
            return float(np.sqrt(np.mean(np.square(cube.quoted_vols()))))
        return float(fallback)
