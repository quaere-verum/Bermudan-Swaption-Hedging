from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class NormalVolCube(Protocol):
    """Protocol for normal-volatility cube objects used by inner pricing models."""

    def normal_vol_batch(
        self,
        expiry: float,
        tenor: float,
        strike: float | None,
        *,
        batch_shape: tuple[int, ...] | None = None,
        n_paths: int | None = None,
    ) -> np.ndarray:
        ...


@dataclass(frozen=True)
class ConstantNormalSwaptionCube:
    """Constant normal-volatility cube for Phase 1 analytical pricing."""

    normal_vol: float

    def normal_vol_batch(
        self,
        expiry: float,
        tenor: float,
        strike: float | None,
        *,
        batch_shape: tuple[int, ...] | None = None,
        n_paths: int | None = None,
    ) -> np.ndarray:
        del expiry, tenor, strike
        if batch_shape is None:
            if n_paths is None:
                raise ValueError("Provide either batch_shape or n_paths when requesting normal volatilities.")
            batch_shape = (int(n_paths),)
        return np.full(batch_shape, self.normal_vol, dtype=np.float64)

    def to_metadata(self) -> dict[str, Any]:
        return {"type": "constant_normal", "normal_vol": float(self.normal_vol)}

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> "ConstantNormalSwaptionCube":
        if metadata.get("type") != "constant_normal":
            raise ValueError(f"Unsupported swaption cube type: {metadata.get('type')!r}")
        return cls(normal_vol=float(metadata["normal_vol"]))


@dataclass(frozen=True)
class GridNormalSwaptionCube:
    """
    Expiry/tenor normal-volatility grid with bilinear interpolation.

    Parameters
    ----------
    expiries:
        Strictly increasing expiry grid of shape `(n_expiries,)`.
    tenors:
        Strictly increasing underlying tenor grid of shape `(n_tenors,)`.
    normal_vols:
        Normal volatilities of shape `(n_expiries, n_tenors)`.

    Convention
    ----------
    Queries outside the quoted grid are clamped to the nearest edge. This keeps
    outer-model calibration deterministic for sparse toy surfaces while making
    the edge behavior explicit in metadata.
    """

    expiries: np.ndarray
    tenors: np.ndarray
    normal_vols: np.ndarray

    def __post_init__(self) -> None:
        expiries = np.asarray(self.expiries, dtype=np.float64)
        tenors = np.asarray(self.tenors, dtype=np.float64)
        normal_vols = np.asarray(self.normal_vols, dtype=np.float64)
        if expiries.ndim != 1 or tenors.ndim != 1:
            raise ValueError("expiries and tenors must be one-dimensional arrays.")
        if expiries.size == 0 or tenors.size == 0:
            raise ValueError("expiry and tenor grids must be non-empty.")
        if np.any(np.diff(expiries) <= 0.0) or np.any(np.diff(tenors) <= 0.0):
            raise ValueError("expiry and tenor grids must be strictly increasing.")
        if normal_vols.shape != (expiries.size, tenors.size):
            raise ValueError(
                "normal_vols must have shape "
                f"({expiries.size}, {tenors.size}), got {normal_vols.shape}."
            )
        if not np.isfinite(normal_vols).all() or np.any(normal_vols < 0.0):
            raise ValueError("normal_vols must be finite and non-negative.")
        object.__setattr__(self, "expiries", expiries)
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "normal_vols", normal_vols)

    def normal_vol_batch(
        self,
        expiry: float,
        tenor: float,
        strike: float | None,
        *,
        batch_shape: tuple[int, ...] | None = None,
        n_paths: int | None = None,
    ) -> np.ndarray:
        del strike
        if batch_shape is None:
            if n_paths is None:
                raise ValueError("Provide either batch_shape or n_paths when requesting normal volatilities.")
            batch_shape = (int(n_paths),)
        vol = self.normal_vol(float(expiry), float(tenor))
        return np.full(batch_shape, vol, dtype=np.float64)

    def normal_vol(self, expiry: float, tenor: float) -> float:
        expiry_value = float(np.clip(expiry, self.expiries[0], self.expiries[-1]))
        tenor_value = float(np.clip(tenor, self.tenors[0], self.tenors[-1]))
        expiry_idx = int(np.searchsorted(self.expiries, expiry_value, side="right") - 1)
        tenor_idx = int(np.searchsorted(self.tenors, tenor_value, side="right") - 1)
        expiry_idx = min(max(expiry_idx, 0), self.expiries.size - 2) if self.expiries.size > 1 else 0
        tenor_idx = min(max(tenor_idx, 0), self.tenors.size - 2) if self.tenors.size > 1 else 0

        if self.expiries.size == 1:
            expiry_weight = 0.0
            expiry_hi = expiry_idx
        else:
            expiry_hi = expiry_idx + 1
            expiry_weight = (expiry_value - self.expiries[expiry_idx]) / (
                self.expiries[expiry_hi] - self.expiries[expiry_idx]
            )
        if self.tenors.size == 1:
            tenor_weight = 0.0
            tenor_hi = tenor_idx
        else:
            tenor_hi = tenor_idx + 1
            tenor_weight = (tenor_value - self.tenors[tenor_idx]) / (
                self.tenors[tenor_hi] - self.tenors[tenor_idx]
            )

        v00 = self.normal_vols[expiry_idx, tenor_idx]
        v10 = self.normal_vols[expiry_hi, tenor_idx]
        v01 = self.normal_vols[expiry_idx, tenor_hi]
        v11 = self.normal_vols[expiry_hi, tenor_hi]
        low = (1.0 - expiry_weight) * v00 + expiry_weight * v10
        high = (1.0 - expiry_weight) * v01 + expiry_weight * v11
        return float((1.0 - tenor_weight) * low + tenor_weight * high)

    def quoted_vols(self) -> np.ndarray:
        return np.asarray(self.normal_vols, dtype=np.float64).reshape(-1)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "type": "grid_normal",
            "expiries": self.expiries.tolist(),
            "tenors": self.tenors.tolist(),
            "normal_vols": self.normal_vols.tolist(),
            "extrapolation": "clamp",
        }

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> "GridNormalSwaptionCube":
        if metadata.get("type") not in {"grid_normal", "normal_vol_surface"}:
            raise ValueError(f"Unsupported swaption cube type: {metadata.get('type')!r}")
        return cls(
            expiries=np.asarray(metadata["expiries"], dtype=np.float64),
            tenors=np.asarray(metadata["tenors"], dtype=np.float64),
            normal_vols=np.asarray(metadata["normal_vols"], dtype=np.float64),
        )


@dataclass(frozen=True)
class BucketedNormalVolScenarioCube:
    """
    Scenario-aware normal-vol cube with expiry-tenor bucket shocks on the scenario axis.

    Parameters
    ----------
    base_cube:
        Base realized-state normal-vol cube.
    scenario_bucket_keys:
        Tuple of length `n_scenarios` where each entry is either `None` for the base scenario
        or an `(expiry, tenor)` bucket key.
    scenario_shocks:
        Array of shape `(n_scenarios,)` holding additive normal-vol shocks.
    """

    base_cube: ConstantNormalSwaptionCube
    scenario_bucket_keys: tuple[tuple[float, float] | None, ...]
    scenario_shocks: np.ndarray

    def normal_vol_batch(
        self,
        expiry: float,
        tenor: float,
        strike: float | None,
        *,
        batch_shape: tuple[int, ...] | None = None,
        n_paths: int | None = None,
    ) -> np.ndarray:
        if batch_shape is None:
            if n_paths is None:
                raise ValueError("Provide either batch_shape or n_paths when requesting normal volatilities.")
            batch_shape = (self.scenario_shocks.shape[0], int(n_paths))
        if not batch_shape:
            raise ValueError("batch_shape must contain at least a scenario dimension.")
        if batch_shape[0] != self.scenario_shocks.shape[0]:
            raise ValueError(
                f"Scenario batch_shape {batch_shape} is incompatible with "
                f"{self.scenario_shocks.shape[0]} scenario shocks."
            )

        base_vol = self.base_cube.normal_vol_batch(
            expiry,
            tenor,
            strike,
            batch_shape=batch_shape,
            n_paths=n_paths,
        )
        scenario_mask = np.asarray(
            [
                bucket is not None
                and np.isclose(bucket[0], float(expiry), atol=1.0e-10)
                and np.isclose(bucket[1], float(tenor), atol=1.0e-10)
                for bucket in self.scenario_bucket_keys
            ],
            dtype=np.float64,
        )
        shaped_mask = scenario_mask.reshape((scenario_mask.shape[0],) + (1,) * (len(batch_shape) - 1))
        shaped_shocks = self.scenario_shocks.reshape((self.scenario_shocks.shape[0],) + (1,) * (len(batch_shape) - 1))
        return base_vol + shaped_mask * shaped_shocks
