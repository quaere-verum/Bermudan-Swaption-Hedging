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
from rates_hedging.simulation.runner import (
    build_inner_model,
    build_instrument,
    build_strategy,
    run_hedging_experiment,
)


@hydra.main(version_base=None, config_path="../configs", config_name="run_experiment")
def main(cfg: DictConfig) -> None:
    config = to_plain_config(cfg["experiment"])
    logging_config = to_plain_config(cfg.get("logging", {}))
    output_dir = resolve_path(
        config.get("outputs", {}).get("directory"),
        hydra_output_dir(),
    )
    artifact_dir = resolve_path(
        config["outer_artifacts"].get("directory"),
        output_dir / "outer_artifacts" / config["outer_model"]["name"] / config["outer_model"]["scenario_id"],
    )

    outer_model = build_outer_model(config["outer_model"]["name"])
    artifacts = outer_model.generate_artifacts(
        config["outer_model"],
        artifact_dir,
        mode=config["outer_artifacts"].get("mode", "load_or_generate"),
    )
    market_states_path = ensure_market_state_log(
        artifacts,
        enabled=bool(logging_config.get("export_market_states", True)),
    )
    write_artifact_manifest(
        destination_dir=output_dir,
        config=config["outer_artifacts"],
        artifacts=artifacts,
        market_states_path=market_states_path,
    )

    target = build_instrument(config["target"])
    hedge_instruments = [build_instrument(item) for item in config["hedge_instruments"]]
    inner_model = build_inner_model(config["inner_model"])
    strategy = build_strategy(config["strategy"])

    run_hedging_experiment(
        target=target,
        hedge_instruments=hedge_instruments,
        strategy=strategy,
        inner_model=inner_model,
        outer_artifacts=artifacts,
        config=config,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
