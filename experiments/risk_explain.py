from __future__ import annotations

from pathlib import Path
import sys

import hydra
import pandas as pd
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (  # noqa: E402
    build_outer_model,
    ensure_market_state_log,
    hydra_output_dir,
    resolve_path,
    write_artifact_manifest,
)
from rates_hedging.analytics.risk_explain import build_risk_explain  # noqa: E402
from rates_hedging.core.config import save_config, to_plain_config  # noqa: E402
from rates_hedging.simulation.runner import (  # noqa: E402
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
    configured_hedge_instruments = [build_instrument(item) for item in config["hedge_instruments"]]
    inner_model = build_inner_model(config["inner_model"])
    strategy = build_strategy(config["strategy"])

    result = run_hedging_experiment(
        target=target,
        hedge_instruments=configured_hedge_instruments,
        strategy=strategy,
        inner_model=inner_model,
        outer_artifacts=artifacts,
        config=config,
        output_dir=output_dir,
    )

    full_hedge_universe = strategy.generated_hedge_instruments() + configured_hedge_instruments
    explain = build_risk_explain(
        target=target,
        hedge_instruments=full_hedge_universe,
        strategy=strategy,
        inner_model=inner_model,
        outer_artifacts=artifacts,
        sparse_trajectory=result.sparse_trajectory,
        position_trajectory=result.position_trajectory,
    )

    explain.interval_table.to_parquet(output_dir / "risk_explain_intervals.parquet", index=False, engine="pyarrow")
    explain.bucket_table.to_parquet(output_dir / "risk_explain_buckets.parquet", index=False, engine="pyarrow")
    explain.regime_summary.to_parquet(output_dir / "risk_explain_regime_summary.parquet", index=False, engine="pyarrow")
    if explain.exercise_summary is not None:
        explain.exercise_summary.to_parquet(
            output_dir / "risk_explain_exercise_summary.parquet",
            index=False,
            engine="pyarrow",
        )

    save_config(
        {
            "experiment": config,
            "metrics": result.metrics,
            "risk_explain_tables": {
                "interval_table_rows": int(explain.interval_table.shape[0]),
                "bucket_table_rows": int(explain.bucket_table.shape[0]),
                "regime_summary_rows": int(explain.regime_summary.shape[0]),
                "exercise_summary_rows": None if explain.exercise_summary is None else int(explain.exercise_summary.shape[0]),
            },
        },
        output_dir / "risk_explain_manifest.yaml",
    )


if __name__ == "__main__":
    main()
