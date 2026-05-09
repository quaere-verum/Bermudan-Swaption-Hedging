from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping

import hydra
from hydra.core.hydra_config import HydraConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rates_hedging.core.artifacts import (  # noqa: E402
    OuterSimulationArtifacts,
    export_market_states_parquet,
)
from rates_hedging.core.config import save_config, to_plain_config  # noqa: E402
from rates_hedging.models.outer.deterministic_curve import (  # noqa: E402
    DeterministicCurveOuterModel,
)
from rates_hedging.models.outer.gaussian_curve import (  # noqa: E402
    SimpleGaussianCurveOuterModel,
)
from rates_hedging.models.outer.hull_white_1f import HullWhite1FOuterModel  # noqa: E402
from rates_hedging.models.outer.swap_market_bergomi import (  # noqa: E402
    SwapMarketBergomiOuterModel,
)


def build_outer_model(name: str):
    if name == "deterministic_curve":
        return DeterministicCurveOuterModel()
    if name == "simple_gaussian_curve":
        return SimpleGaussianCurveOuterModel()
    if name == "hull_white_1f":
        return HullWhite1FOuterModel()
    if name == "swap_market_bergomi":
        return SwapMarketBergomiOuterModel()
    raise ValueError(f"Unsupported outer model: {name}")


def hydra_output_dir() -> Path:
    """Return the current Hydra run directory."""

    return Path(HydraConfig.get().runtime.output_dir)


def resolve_path(path_value: str | None, default: Path) -> Path:
    """Resolve an optional config path relative to the original working directory."""

    if path_value is None:
        return default
    path = Path(path_value)
    if path.is_absolute():
        return path
    return Path(hydra.utils.get_original_cwd()) / path


def ensure_market_state_log(
    artifacts: OuterSimulationArtifacts,
    *,
    enabled: bool,
) -> Path | None:
    """Persist a tabular market-state log alongside the outer artifacts."""

    if not enabled:
        return None
    destination = artifacts.directory / "market_states.parquet"
    export_market_states_parquet(artifacts, destination)
    return destination


def write_artifact_manifest(
    *,
    destination_dir: Path,
    config: Mapping[str, Any],
    artifacts: OuterSimulationArtifacts,
    market_states_path: Path | None,
) -> None:
    """Log artifact metadata into the Hydra run directory."""

    destination_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "artifact_directory": str(artifacts.directory),
        "market_states_path": None if market_states_path is None else str(market_states_path),
        "times_shape": list(artifacts.times.shape),
        "curve_node_times_shape": list(artifacts.curve_node_times.shape),
        "zero_rate_paths_shape": list(artifacts.zero_rate_paths.shape),
        "cash_numeraire_shape": list(artifacts.cash_numeraire.shape),
        "factor_paths_shape": None if artifacts.factor_paths is None else list(artifacts.factor_paths.shape),
        "coterminal_swap_rate_paths_shape": (
            None
            if artifacts.coterminal_swap_rate_paths is None
            else list(artifacts.coterminal_swap_rate_paths.shape)
        ),
        "raw_coterminal_swap_rate_paths_shape": (
            None
            if artifacts.raw_coterminal_swap_rate_paths is None
            else list(artifacts.raw_coterminal_swap_rate_paths.shape)
        ),
        "adapter_coterminal_swap_rate_paths_shape": (
            None
            if artifacts.adapter_coterminal_swap_rate_paths is None
            else list(artifacts.adapter_coterminal_swap_rate_paths.shape)
        ),
        "bergomi_variance_paths_shape": (
            None if artifacts.bergomi_variance_paths is None else list(artifacts.bergomi_variance_paths.shape)
        ),
        "funding_discount_to_terminal_shape": (
            None
            if artifacts.funding_discount_to_terminal is None
            else list(artifacts.funding_discount_to_terminal.shape)
        ),
        "metadata": artifacts.metadata,
        "config": to_plain_config(config),
    }
    save_config(manifest, destination_dir / "outer_artifacts_manifest.yaml")
