from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from omegaconf import DictConfig, OmegaConf


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config into a plain Python dictionary."""

    config = OmegaConf.load(Path(path))
    return to_plain_config(config)


def to_plain_config(config: Mapping[str, Any] | DictConfig) -> dict[str, Any]:
    """Convert an OmegaConf config to a plain Python dictionary."""

    if OmegaConf.is_config(config):
        return OmegaConf.to_container(config, resolve=True)  # type: ignore[return-value]
    return dict(config)


def save_config(config: Mapping[str, Any], path: str | Path) -> None:
    """Save a config mapping as YAML."""

    OmegaConf.save(config=OmegaConf.create(dict(config)), f=str(path))
