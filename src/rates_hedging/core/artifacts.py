from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.core.swaption_cube import ConstantNormalSwaptionCube, GridNormalSwaptionCube, NormalVolCube


def make_config_hash(config: Mapping[str, Any]) -> str:
    """Create a deterministic hash for a JSON-serializable config mapping."""

    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OuterSimulationArtifacts:
    directory: Path
    times: np.ndarray
    curve_node_times: np.ndarray
    zero_rate_paths: np.ndarray
    cash_numeraire: np.ndarray
    metadata: dict[str, Any]
    factor_paths: np.ndarray | None = None
    model_name: str | None = None
    model_params: dict[str, Any] | None = None
    swaption_cube: NormalVolCube | None = None
    coterminal_swap_rate_paths: np.ndarray | None = None
    raw_coterminal_swap_rate_paths: np.ndarray | None = None
    adapter_coterminal_swap_rate_paths: np.ndarray | None = None
    bergomi_variance_paths: np.ndarray | None = None
    funding_discount_to_terminal: np.ndarray | None = None

    def state_batch(
        self,
        time_idx: int,
        path_indices: np.ndarray | None = None,
    ) -> MarketStateBatch:
        """Return a batched market state for a given time index."""

        if path_indices is None:
            path_indices = np.arange(self.zero_rate_paths.shape[0], dtype=np.int64)
        zero_rates = self.zero_rate_paths[path_indices, time_idx, :]
        cash_numeraire = self.cash_numeraire[path_indices, time_idx]
        factor_values = None
        if self.factor_paths is not None:
            factor_values = self.factor_paths[path_indices, time_idx, :]
        coterminal_swap_rates = None
        if self.coterminal_swap_rate_paths is not None:
            coterminal_swap_rates = self.coterminal_swap_rate_paths[path_indices, time_idx, :]
        adapter_coterminal_swap_rates = None
        if self.adapter_coterminal_swap_rate_paths is not None:
            adapter_coterminal_swap_rates = self.adapter_coterminal_swap_rate_paths[path_indices, time_idx, :]
        bergomi_variances = None
        if self.bergomi_variance_paths is not None:
            bergomi_variances = self.bergomi_variance_paths[path_indices, time_idx, :]
        funding_discount = None
        if self.funding_discount_to_terminal is not None:
            funding_discount = self.funding_discount_to_terminal[path_indices, time_idx]
        return MarketStateBatch(
            time=float(self.times[time_idx]),
            path_indices=np.asarray(path_indices, dtype=np.int64),
            curve_node_times=self.curve_node_times,
            zero_rates=zero_rates,
            cash_numeraire=cash_numeraire,
            calibration_curve_node_times=self.curve_node_times,
            calibration_zero_rates=zero_rates,
            factor_values=factor_values,
            model_name=self.model_name,
            model_params=self.model_params,
            swaption_cube=self.swaption_cube,
            coterminal_swap_rates=coterminal_swap_rates,
            adapter_coterminal_swap_rates=adapter_coterminal_swap_rates,
            bergomi_variances=bergomi_variances,
            funding_discount_to_terminal=funding_discount,
        )


def market_states_frame(artifacts: OuterSimulationArtifacts) -> pd.DataFrame:
    """
    Flatten outer-simulation market states into a Parquet-friendly table.

    Parameters
    ----------
    artifacts:
        Outer simulation artifacts with shapes
        `zero_rate_paths: (n_paths, n_times, n_curve_nodes)` and
        `cash_numeraire: (n_paths, n_times)`.

    Returns
    -------
    pd.DataFrame
        Wide table with one row per `(path_id, time_idx)` pair.
    """

    n_paths, n_times, n_curve_nodes = artifacts.zero_rate_paths.shape
    row_count = n_paths * n_times
    path_ids = np.repeat(np.arange(n_paths, dtype=np.int64), n_times)
    time_idx = np.tile(np.arange(n_times, dtype=np.int64), n_paths)
    times = np.tile(artifacts.times, n_paths)

    data: dict[str, Any] = {
        "path_id": path_ids,
        "time_idx": time_idx,
        "time": times,
        "cash_numeraire": artifacts.cash_numeraire.reshape(row_count),
    }
    flat_zero_rates = artifacts.zero_rate_paths.reshape(row_count, n_curve_nodes)
    for node_idx, node_time in enumerate(artifacts.curve_node_times):
        label = str(node_time).replace(".", "p")
        data[f"zero_rate_t{label}"] = flat_zero_rates[:, node_idx]

    if artifacts.factor_paths is not None:
        flat_factors = artifacts.factor_paths.reshape(row_count, artifacts.factor_paths.shape[2])
        for factor_idx in range(flat_factors.shape[1]):
            data[f"factor_{factor_idx}"] = flat_factors[:, factor_idx]

    if artifacts.coterminal_swap_rate_paths is not None:
        flat_swaps = artifacts.coterminal_swap_rate_paths.reshape(
            row_count,
            artifacts.coterminal_swap_rate_paths.shape[2],
        )
        for tenor_idx in range(flat_swaps.shape[1]):
            data[f"coterminal_swap_rate_{tenor_idx}"] = flat_swaps[:, tenor_idx]

    if artifacts.raw_coterminal_swap_rate_paths is not None:
        flat_raw_swaps = artifacts.raw_coterminal_swap_rate_paths.reshape(
            row_count,
            artifacts.raw_coterminal_swap_rate_paths.shape[2],
        )
        for tenor_idx in range(flat_raw_swaps.shape[1]):
            data[f"raw_coterminal_swap_rate_{tenor_idx}"] = flat_raw_swaps[:, tenor_idx]

    if artifacts.adapter_coterminal_swap_rate_paths is not None:
        flat_adapter_swaps = artifacts.adapter_coterminal_swap_rate_paths.reshape(
            row_count,
            artifacts.adapter_coterminal_swap_rate_paths.shape[2],
        )
        for tenor_idx in range(flat_adapter_swaps.shape[1]):
            data[f"adapter_coterminal_swap_rate_{tenor_idx}"] = flat_adapter_swaps[:, tenor_idx]

    if artifacts.bergomi_variance_paths is not None:
        flat_variances = artifacts.bergomi_variance_paths.reshape(
            row_count,
            artifacts.bergomi_variance_paths.shape[2],
        )
        for tenor_idx in range(flat_variances.shape[1]):
            data[f"bergomi_variance_{tenor_idx}"] = flat_variances[:, tenor_idx]

    if artifacts.funding_discount_to_terminal is not None:
        data["funding_discount_to_terminal"] = artifacts.funding_discount_to_terminal.reshape(row_count)

    return pd.DataFrame(data)


def export_market_states_parquet(
    artifacts: OuterSimulationArtifacts,
    destination: Path,
) -> Path:
    """Write the flattened outer market states to a Parquet file."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    market_states_frame(artifacts).to_parquet(destination, index=False, engine="pyarrow")
    return destination


def save_artifacts(
    directory: Path,
    *,
    times: np.ndarray,
    curve_node_times: np.ndarray,
    zero_rate_paths: np.ndarray,
    cash_numeraire: np.ndarray,
    metadata: dict[str, Any],
    factor_paths: np.ndarray | None = None,
    model_name: str | None = None,
    model_params: dict[str, Any] | None = None,
    swaption_cube: NormalVolCube | None = None,
    coterminal_swap_rate_paths: np.ndarray | None = None,
    raw_coterminal_swap_rate_paths: np.ndarray | None = None,
    adapter_coterminal_swap_rate_paths: np.ndarray | None = None,
    bergomi_variance_paths: np.ndarray | None = None,
    funding_discount_to_terminal: np.ndarray | None = None,
    projection_diagnostics: dict[str, Any] | None = None,
) -> OuterSimulationArtifacts:
    """Persist outer simulation artifacts to disk."""

    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "times.npy", times)
    np.save(directory / "curve_node_times.npy", curve_node_times)
    np.save(directory / "zero_rate_paths.npy", zero_rate_paths)
    np.save(directory / "cash_numeraire.npy", cash_numeraire)
    if factor_paths is not None:
        np.save(directory / "factor_paths.npy", factor_paths)
    if coterminal_swap_rate_paths is not None:
        np.save(directory / "coterminal_swap_rate_paths.npy", coterminal_swap_rate_paths)
    if raw_coterminal_swap_rate_paths is not None:
        np.save(directory / "raw_coterminal_swap_rate_paths.npy", raw_coterminal_swap_rate_paths)
    if adapter_coterminal_swap_rate_paths is not None:
        np.save(directory / "adapter_coterminal_swap_rate_paths.npy", adapter_coterminal_swap_rate_paths)
    if bergomi_variance_paths is not None:
        np.save(directory / "bergomi_variance_paths.npy", bergomi_variance_paths)
    if funding_discount_to_terminal is not None:
        np.save(directory / "funding_discount_to_terminal.npy", funding_discount_to_terminal)

    metadata_to_write = dict(metadata)
    metadata_to_write.setdefault("created_at", datetime.now(timezone.utc).isoformat())
    metadata_to_write.setdefault("n_paths", int(zero_rate_paths.shape[0]))
    metadata_to_write.setdefault("n_times", int(zero_rate_paths.shape[1]))
    metadata_to_write.setdefault("curve_node_times", curve_node_times.tolist())
    if model_name is not None:
        metadata_to_write["model_name"] = model_name
    if model_params is not None:
        metadata_to_write["model_params"] = model_params
    if coterminal_swap_rate_paths is not None:
        metadata_to_write["coterminal_swap_rate_paths_shape"] = list(coterminal_swap_rate_paths.shape)
    if raw_coterminal_swap_rate_paths is not None:
        metadata_to_write["raw_coterminal_swap_rate_paths_shape"] = list(raw_coterminal_swap_rate_paths.shape)
    if adapter_coterminal_swap_rate_paths is not None:
        metadata_to_write["adapter_coterminal_swap_rate_paths_shape"] = list(
            adapter_coterminal_swap_rate_paths.shape
        )
    if bergomi_variance_paths is not None:
        metadata_to_write["bergomi_variance_paths_shape"] = list(bergomi_variance_paths.shape)
    if funding_discount_to_terminal is not None:
        metadata_to_write["funding_discount_to_terminal_shape"] = list(funding_discount_to_terminal.shape)
    if projection_diagnostics is not None:
        if projection_diagnostics.get("adapter_method") is not None:
            metadata_to_write["adapter_diagnostics"] = projection_diagnostics
        else:
            metadata_to_write["projection_diagnostics"] = projection_diagnostics

    with (directory / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata_to_write, handle, indent=2, sort_keys=True)

    if isinstance(swaption_cube, (ConstantNormalSwaptionCube, GridNormalSwaptionCube)):
        cube_metadata = swaption_cube.to_metadata()
        with (directory / "swaption_cube_metadata.json").open("w", encoding="utf-8") as handle:
            json.dump(cube_metadata, handle, indent=2, sort_keys=True)
        if isinstance(swaption_cube, ConstantNormalSwaptionCube):
            cube_array = np.asarray([swaption_cube.normal_vol], dtype=np.float64)
        else:
            cube_array = np.asarray(swaption_cube.normal_vols, dtype=np.float64)
        np.save(directory / "swaption_normal_vol_cube.npy", cube_array)

    return load_artifacts(directory)


def load_artifacts(directory: Path) -> OuterSimulationArtifacts:
    """Load outer simulation artifacts from disk."""

    times = np.load(directory / "times.npy")
    curve_node_times = np.load(directory / "curve_node_times.npy")
    zero_rate_paths = np.load(directory / "zero_rate_paths.npy")
    cash_numeraire = np.load(directory / "cash_numeraire.npy")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    factor_path_file = directory / "factor_paths.npy"
    factor_paths = np.load(factor_path_file) if factor_path_file.exists() else None
    coterminal_swap_rate_path_file = directory / "coterminal_swap_rate_paths.npy"
    coterminal_swap_rate_paths = (
        np.load(coterminal_swap_rate_path_file) if coterminal_swap_rate_path_file.exists() else None
    )
    raw_coterminal_swap_rate_path_file = directory / "raw_coterminal_swap_rate_paths.npy"
    raw_coterminal_swap_rate_paths = (
        np.load(raw_coterminal_swap_rate_path_file) if raw_coterminal_swap_rate_path_file.exists() else None
    )
    adapter_coterminal_swap_rate_path_file = directory / "adapter_coterminal_swap_rate_paths.npy"
    adapter_coterminal_swap_rate_paths = (
        np.load(adapter_coterminal_swap_rate_path_file)
        if adapter_coterminal_swap_rate_path_file.exists()
        else None
    )
    bergomi_variance_path_file = directory / "bergomi_variance_paths.npy"
    bergomi_variance_paths = np.load(bergomi_variance_path_file) if bergomi_variance_path_file.exists() else None
    funding_discount_file = directory / "funding_discount_to_terminal.npy"
    funding_discount_to_terminal = np.load(funding_discount_file) if funding_discount_file.exists() else None

    cube_metadata_path = directory / "swaption_cube_metadata.json"
    swaption_cube = None
    if cube_metadata_path.exists():
        cube_metadata = json.loads(cube_metadata_path.read_text(encoding="utf-8"))
        cube_type = cube_metadata.get("type")
        if cube_type == "constant_normal":
            swaption_cube = ConstantNormalSwaptionCube.from_metadata(cube_metadata)
        elif cube_type in {"grid_normal", "normal_vol_surface"}:
            swaption_cube = GridNormalSwaptionCube.from_metadata(cube_metadata)
        else:
            raise ValueError(f"Unsupported swaption cube type in artifacts: {cube_type!r}")

    return OuterSimulationArtifacts(
        directory=directory,
        times=np.asarray(times, dtype=np.float64),
        curve_node_times=np.asarray(curve_node_times, dtype=np.float64),
        zero_rate_paths=np.asarray(zero_rate_paths, dtype=np.float64),
        cash_numeraire=np.asarray(cash_numeraire, dtype=np.float64),
        metadata=metadata,
        factor_paths=None if factor_paths is None else np.asarray(factor_paths, dtype=np.float64),
        model_name=metadata.get("model_name"),
        model_params=metadata.get("model_params"),
        swaption_cube=swaption_cube,
        coterminal_swap_rate_paths=(
            None if coterminal_swap_rate_paths is None else np.asarray(coterminal_swap_rate_paths, dtype=np.float64)
        ),
        raw_coterminal_swap_rate_paths=(
            None
            if raw_coterminal_swap_rate_paths is None
            else np.asarray(raw_coterminal_swap_rate_paths, dtype=np.float64)
        ),
        adapter_coterminal_swap_rate_paths=(
            None
            if adapter_coterminal_swap_rate_paths is None
            else np.asarray(adapter_coterminal_swap_rate_paths, dtype=np.float64)
        ),
        bergomi_variance_paths=(
            None if bergomi_variance_paths is None else np.asarray(bergomi_variance_paths, dtype=np.float64)
        ),
        funding_discount_to_terminal=(
            None if funding_discount_to_terminal is None else np.asarray(funding_discount_to_terminal, dtype=np.float64)
        ),
    )


def artifact_metadata(
    *,
    model_name: str,
    scenario_id: str,
    config_hash: str,
    seed: int | None,
    version: str = "phase1",
) -> dict[str, Any]:
    """Build standard metadata for outer artifacts."""

    return {
        "model_name": model_name,
        "scenario_id": scenario_id,
        "config_hash": config_hash,
        "seed": seed,
        "version": version,
    }


def ensure_compatible_artifacts(
    directory: Path,
    config_hash: str,
    *,
    mode: str = "load_or_generate",
) -> OuterSimulationArtifacts | None:
    """Load compatible artifacts or decide whether regeneration is required."""

    if not directory.exists():
        return None

    artifacts = load_artifacts(directory)
    existing_hash = artifacts.metadata.get("config_hash")
    if existing_hash == config_hash:
        return artifacts

    if mode == "error_if_incompatible":
        raise ValueError(
            f"Artifact directory {directory} has config_hash={existing_hash}, "
            f"expected {config_hash}."
        )
    if mode == "regenerate":
        return None
    return None
