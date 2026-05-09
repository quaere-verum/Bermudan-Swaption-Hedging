from __future__ import annotations

from pathlib import Path
import sys

import hydra
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    build_outer_model,
    ensure_market_state_log,
    hydra_output_dir,
    resolve_path,
    write_artifact_manifest,
)
from rates_hedging.core.config import to_plain_config


@hydra.main(version_base=None, config_path="../configs", config_name="generate_outer_artifacts")
def main(cfg: DictConfig) -> None:
    outer_model_config = to_plain_config(cfg["outer_model"])
    outer_artifacts_config = to_plain_config(cfg["outer_artifacts"])
    logging_config = to_plain_config(cfg.get("logging", {}))
    artifact_dir = resolve_path(
        outer_artifacts_config.get("directory"),
        hydra_output_dir() / "outer_artifacts" / outer_model_config["name"] / outer_model_config["scenario_id"],
    )
    model = build_outer_model(outer_model_config["name"])
    artifacts = model.generate_artifacts(
        outer_model_config,
        artifact_dir,
        mode=outer_artifacts_config.get("mode", "load_or_generate"),
    )
    market_states_path = ensure_market_state_log(
        artifacts,
        enabled=bool(logging_config.get("export_market_states", True)),
    )
    write_artifact_manifest(
        destination_dir=hydra_output_dir(),
        config={"outer_model": outer_model_config, "outer_artifacts": outer_artifacts_config},
        artifacts=artifacts,
        market_states_path=market_states_path,
    )


if __name__ == "__main__":
    main()
