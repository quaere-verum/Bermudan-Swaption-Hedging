"""Semi-static portfolio ladder representation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.hedges.semi_static.diagnostics import SemiStaticFitDiagnostics
from rates_hedging.hedges.semi_static.universe import stage_instrument_values
from rates_hedging.models.inner.affine_gaussian import AffineGaussianInnerModel


@dataclass(frozen=True)
class SemiStaticPortfolioStep:
    """One stage of a semi-static Bermudan hedge portfolio ladder."""

    step_index: int
    start_time: float
    exercise_time: float
    feature_bond_maturities: np.ndarray
    input_indices: np.ndarray
    raw_w1: np.ndarray
    raw_b: np.ndarray
    raw_w2: np.ndarray
    feature_means: np.ndarray
    feature_stds: np.ndarray
    target_std: float
    bond_maturities: np.ndarray
    bond_quantities: np.ndarray
    option_types: list[str]
    option_expiries: np.ndarray
    option_bond_maturities: np.ndarray
    option_strikes: np.ndarray
    option_quantities: np.ndarray
    diagnostics: SemiStaticFitDiagnostics
    explicit_instruments: tuple[Any, ...] = ()
    explicit_quantities: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    explicit_metadata: pd.DataFrame | None = None
    instrument_fit_summary: dict[str, Any] | None = None

    def _safe_feature_stds(self) -> np.ndarray:
        return np.where(np.abs(self.feature_stds) > 1.0e-14, self.feature_stds, 1.0)

    def feature_values_from_state(
        self,
        state: MarketStateBatch,
        inner_model: AffineGaussianInnerModel,
    ) -> np.ndarray:
        return inner_model.bond_price_batch(
            state.time,
            state,
            self.feature_bond_maturities,
        )

    def network_payoff_from_features_batch(self, features: np.ndarray) -> np.ndarray:
        features_norm = (features - self.feature_means[None, :]) / self._safe_feature_stds()[None, :]
        selected = features_norm[:, self.input_indices]
        hidden = np.maximum(self.raw_w1[None, :] * selected + self.raw_b[None, :], 0.0)
        return self.target_std * (hidden @ self.raw_w2)

    def price_batch(
        self,
        state: MarketStateBatch,
        inner_model: AffineGaussianInnerModel,
    ) -> np.ndarray:
        values = np.zeros(state.n_paths, dtype=np.float64)
        if self.bond_quantities.size:
            bond_prices = inner_model.bond_price_batch(state.time, state, self.bond_maturities)
            values += bond_prices @ self.bond_quantities
        for option_type, expiry, maturity, strike, quantity in zip(
            self.option_types,
            self.option_expiries,
            self.option_bond_maturities,
            self.option_strikes,
            self.option_quantities,
            strict=True,
        ):
            option_price = inner_model.bond_option_price_batch(
                state.time,
                state,
                expiry_time=float(expiry),
                bond_maturity=float(maturity),
                strike=float(strike),
                option_type=option_type,
            )
            values += quantity * option_price
        if self.explicit_quantities.size:
            instrument_values = stage_instrument_values(
                self.explicit_instruments,
                valuation_time=state.time,
                state=state,
                inner_model=inner_model,
                settlement_aware=False,
            )
            values += instrument_values @ self.explicit_quantities
        return values

    def payoff_batch(
        self,
        state: MarketStateBatch,
        inner_model: AffineGaussianInnerModel,
    ) -> np.ndarray:
        values = np.zeros(state.n_paths, dtype=np.float64)
        if self.bond_quantities.size:
            bond_prices = inner_model.bond_price_batch(state.time, state, self.bond_maturities)
            values += bond_prices @ self.bond_quantities
        for option_type, maturity, strike, quantity in zip(
            self.option_types,
            self.option_bond_maturities,
            self.option_strikes,
            self.option_quantities,
            strict=True,
        ):
            underlying = inner_model.bond_price_batch(
                state.time,
                state,
                np.asarray([maturity], dtype=np.float64),
            )[:, 0]
            if option_type == "call":
                intrinsic = np.maximum(underlying - strike, 0.0)
            else:
                intrinsic = np.maximum(strike - underlying, 0.0)
            values += quantity * intrinsic
        if self.explicit_quantities.size:
            instrument_values = stage_instrument_values(
                self.explicit_instruments,
                valuation_time=state.time,
                state=state,
                inner_model=inner_model,
                settlement_aware=True,
            )
            values += instrument_values @ self.explicit_quantities
        return values


__all__ = ["SemiStaticPortfolioStep"]
