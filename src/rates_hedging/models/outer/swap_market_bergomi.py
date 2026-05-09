from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from rates_hedging.core.curves import discount_factors_batch, par_swap_rate_batch, swap_annuity_batch
from rates_hedging.core.grids import time_grid
from rates_hedging.core.swaption_cube import ConstantNormalSwaptionCube
from rates_hedging.models.outer.base import OuterSimulationModel


class SwapMarketBergomiOuterModel(OuterSimulationModel):
    """
    Coterminal swap-market Bergomi-style physical outer model.

    The primary state is a vector of coterminal swap rates and variance states.
    For compatibility with the rest of the framework, each raw SMBM state is
    adapted to a synthetic arbitrage-free single-curve zero-rate view without
    mutating the simulated coterminal swap rates. Cash accrual is pathwise and
    driven by the short-tenor rate implied by that synthetic curve.
    """

    name = "swap_market_bergomi"

    def generate_paths(self, config: Mapping[str, Any]) -> tuple:
        n_paths = int(config["n_paths"])
        grid_cfg = config["times"]
        times = time_grid(float(grid_cfg["start"]), float(grid_cfg["end"]), float(grid_cfg["dt"]))
        configured_curve_node_times, initial_zero_rates = self.curve_from_config(config)
        coterminal_expiries = np.asarray(config["coterminal_expiries"], dtype=np.float64)
        terminal_maturity = float(config.get("terminal_maturity", times[-1]))
        payment_frequency = float(config.get("payment_frequency", 1.0))
        seed = int(config.get("seed", 0))
        measure = str(config.get("measure", "physical")).lower()
        if measure != "physical":
            raise ValueError("SwapMarketBergomiOuterModel now supports physical outer dynamics only.")
        cube = self.cube_from_config(config)
        curve_node_times = self._augmented_curve_node_times(
            configured_curve_node_times,
            times=times,
            coterminal_dates=np.r_[coterminal_expiries, terminal_maturity],
        )

        self._validate_coterminal_grid(coterminal_expiries, terminal_maturity, payment_frequency)

        n_times = times.shape[0]
        n_tenors = coterminal_expiries.shape[0]
        initial_swap_rates = np.asarray(
            config.get(
                "initial_swap_rates",
                self._initial_coterminal_swap_rates(
                    configured_curve_node_times,
                    initial_zero_rates,
                    coterminal_expiries,
                    terminal_maturity,
                ),
            ),
            dtype=np.float64,
        )
        initial_variances = self._initial_variances_from_config(
            config,
            cube=cube,
            coterminal_expiries=coterminal_expiries,
            terminal_maturity=terminal_maturity,
        )
        if initial_swap_rates.shape != (n_tenors,):
            raise ValueError("initial_swap_rates must have one value per coterminal expiry.")
        if initial_variances.shape != (n_tenors,):
            raise ValueError("initial_variances must have one value per coterminal expiry.")

        vol_of_vol = np.asarray(config.get("vol_of_vol", [0.8] * n_tenors), dtype=np.float64)
        rate_vol_scales = np.asarray(config.get("rate_vol_scales", [1.0] * n_tenors), dtype=np.float64)
        if vol_of_vol.shape != (n_tenors,) or rate_vol_scales.shape != (n_tenors,):
            raise ValueError("vol_of_vol and rate_vol_scales must have one value per coterminal expiry.")

        rate_corr_decay = float(config.get("rate_correlation_decay", 4.0))
        variance_corr_decay = float(config.get("variance_correlation_decay", rate_corr_decay))
        rate_variance_correlation = float(config.get("rate_variance_correlation", -0.4))
        variance_floor = float(config.get("variance_floor", 1.0e-10))
        rate_floor = float(config.get("rate_floor", -0.05))
        rate_cap = float(config.get("rate_cap", 0.25))
        apply_rate_bounds = bool(config.get("apply_rate_bounds", False))
        variance_mean_reversion = np.asarray(
            config.get("variance_mean_reversion", [1.0] * n_tenors),
            dtype=np.float64,
        )
        if variance_mean_reversion.shape != (n_tenors,):
            raise ValueError("variance_mean_reversion must have one value per coterminal expiry.")
        curve_adapter_config = dict(config.get("curve_adapter", {}))
        fail_on_basis_above = curve_adapter_config.get("fail_on_basis_above")
        physical_drift_config = dict(config.get("physical_drift", {}))
        rate_mean_reversion = self._vector_config(
            physical_drift_config,
            "rate_mean_reversion",
            n_tenors,
            default=0.0,
        )
        long_run_swap_rates = self._vector_config(
            physical_drift_config,
            "long_run_swap_rates",
            n_tenors,
            default_array=initial_swap_rates,
        )
        swap_rate_drift = self._vector_config(
            physical_drift_config,
            "swap_rate_drift",
            n_tenors,
            default=0.0,
        )
        variance_factor_drift = self._vector_config(
            physical_drift_config,
            "variance_factor_drift",
            n_tenors,
            default=0.0,
        )

        rng = np.random.default_rng(seed)
        brownian_correlation = self._brownian_correlation(
            coterminal_expiries,
            rate_corr_decay=rate_corr_decay,
            variance_corr_decay=variance_corr_decay,
            rate_variance_correlation=rate_variance_correlation,
        )
        brownian_chol = self._brownian_cholesky(
            coterminal_expiries,
            rate_corr_decay=rate_corr_decay,
            variance_corr_decay=variance_corr_decay,
            rate_variance_correlation=rate_variance_correlation,
        )

        swap_rate_paths = np.empty((n_paths, n_times, n_tenors), dtype=np.float64)
        variance_paths = np.empty((n_paths, n_times, n_tenors), dtype=np.float64)
        variance_factor_paths = np.empty((n_paths, n_times, n_tenors), dtype=np.float64)
        swap_rate_paths[:, 0, :] = initial_swap_rates[None, :]
        variance_paths[:, 0, :] = np.maximum(initial_variances[None, :], variance_floor)
        variance_factor_paths[:, 0, :] = 0.0

        dt = np.diff(times)
        for time_idx, step in enumerate(dt, start=1):
            sqrt_dt = np.sqrt(max(float(step), 0.0))
            normals = rng.standard_normal((n_paths, 2 * n_tenors)) @ brownian_chol.T
            rate_shocks = normals[:, :n_tenors]
            variance_shocks = normals[:, n_tenors:]
            previous_time = float(times[time_idx - 1])
            previous_factors = variance_factor_paths[:, time_idx - 1, :]
            previous_variance = self._bergomi_instantaneous_variance(
                initial_variances=initial_variances,
                vol_of_vol=vol_of_vol,
                mean_reversion=variance_mean_reversion,
                factor_values=previous_factors,
                time=previous_time,
                variance_floor=variance_floor,
            )
            previous_rates = swap_rate_paths[:, time_idx - 1, :]
            local_normal_vol = rate_vol_scales[None, :] * np.sqrt(previous_variance)
            rate_drift = (
                rate_mean_reversion[None, :] * (long_run_swap_rates[None, :] - previous_rates)
                + swap_rate_drift[None, :]
            )

            next_rates = previous_rates + rate_drift * step + local_normal_vol * sqrt_dt * rate_shocks
            if apply_rate_bounds:
                next_rates = np.clip(next_rates, rate_floor, rate_cap)
            expired_mask = coterminal_expiries <= previous_time + 1.0e-12
            if np.any(expired_mask):
                next_rates[:, expired_mask] = previous_rates[:, expired_mask]
            swap_rate_paths[:, time_idx, :] = next_rates

            factor_drift = -variance_mean_reversion[None, :] * previous_factors + variance_factor_drift[None, :]
            next_factors = previous_factors + factor_drift * step + sqrt_dt * variance_shocks
            if np.any(expired_mask):
                next_factors[:, expired_mask] = previous_factors[:, expired_mask]
            variance_factor_paths[:, time_idx, :] = next_factors
            variance_paths[:, time_idx, :] = self._bergomi_instantaneous_variance(
                initial_variances=initial_variances,
                vol_of_vol=vol_of_vol,
                mean_reversion=variance_mean_reversion,
                factor_values=next_factors,
                time=float(times[time_idx]),
                variance_floor=variance_floor,
            )

        raw_swap_rate_paths = np.array(swap_rate_paths, copy=True)

        funding_discount_to_terminal = self._funding_discount_to_terminal(
            times,
            configured_curve_node_times,
            initial_zero_rates,
            terminal_maturity,
        )
        funding_discount_paths = np.broadcast_to(funding_discount_to_terminal[None, :], (n_paths, n_times)).copy()

        zero_rate_paths, adapter_swap_rate_paths, adapter_diagnostics = self._adapted_zero_rate_paths(
            times=times,
            curve_node_times=curve_node_times,
            initial_curve_node_times=configured_curve_node_times,
            initial_zero_rates=initial_zero_rates,
            coterminal_expiries=coterminal_expiries,
            terminal_maturity=terminal_maturity,
            payment_frequency=payment_frequency,
            raw_swap_rate_paths=raw_swap_rate_paths,
            funding_discount_to_terminal=funding_discount_paths,
        )
        if fail_on_basis_above is not None and adapter_diagnostics["max_abs_coterminal_rate_basis"] > float(
            fail_on_basis_above
        ):
            raise ValueError(
                "SMBM curve adapter basis exceeds configured tolerance: "
                f"{adapter_diagnostics['max_abs_coterminal_rate_basis']} > {float(fail_on_basis_above)}."
            )
        cash_numeraire = self._cash_numeraire_from_synthetic_curve(
            times=times,
            curve_node_times=curve_node_times,
            zero_rate_paths=zero_rate_paths,
        )
        # Compatibility factor for affine inner models: the SMBM synthetic curve is the
        # recalibrated deterministic backbone, so the local HW/Gaussian factor is zero.
        factor_paths = np.zeros((n_paths, n_times, 1), dtype=np.float64)
        compatibility_diagnostics = self._compatibility_diagnostics(
            times=times,
            curve_node_times=curve_node_times,
            zero_rate_paths=zero_rate_paths,
            coterminal_expiries=coterminal_expiries,
            terminal_maturity=terminal_maturity,
            payment_frequency=payment_frequency,
            swap_rate_paths=adapter_swap_rate_paths,
            funding_discount_to_terminal=funding_discount_paths,
        )

        input_cube = cube
        if cube is None:
            cube = ConstantNormalSwaptionCube(float(np.sqrt(np.mean(initial_variances))))

        model_params: dict[str, Any] = {
            "coterminal_expiries": coterminal_expiries.tolist(),
            "terminal_maturity": terminal_maturity,
            "payment_frequency": payment_frequency,
            "configured_curve_node_times": configured_curve_node_times.tolist(),
            "augmented_curve_node_times": curve_node_times.tolist(),
            "initial_zero_rates": initial_zero_rates.tolist(),
            "initial_swap_rates": initial_swap_rates.tolist(),
            "initial_variances": initial_variances.tolist(),
            "vol_of_vol": vol_of_vol.tolist(),
            "variance_mean_reversion": variance_mean_reversion.tolist(),
            "rate_vol_scales": rate_vol_scales.tolist(),
            "rate_correlation_decay": rate_corr_decay,
            "variance_correlation_decay": variance_corr_decay,
            "rate_variance_correlation": rate_variance_correlation,
            "apply_rate_bounds": apply_rate_bounds,
            "measure": "physical",
            "dynamics": "physical_measure_swap_rate_bergomi",
            "physical_drift": {
                "rate_mean_reversion": rate_mean_reversion.tolist(),
                "long_run_swap_rates": long_run_swap_rates.tolist(),
                "swap_rate_drift": swap_rate_drift.tolist(),
                "variance_factor_drift": variance_factor_drift.tolist(),
            },
            "calibration": {
                "curve_source": "market_data.curve" if "market_data" in config else "top_level_curve",
                "swaption_surface_source": self._surface_source(config),
                "initial_variance_method": self._initial_variance_method(config, input_cube),
            },
            "curve_adapter": {
                "method": curve_adapter_config.get("method", "positive_discount_fit"),
                "smoothness_weight": float(curve_adapter_config.get("smoothness_weight", 0.0)),
                "fail_on_basis_above": fail_on_basis_above,
            },
            "compatibility_diagnostics": compatibility_diagnostics,
            "adapter_diagnostics": adapter_diagnostics,
            "funding": {
                "type": "pathwise_synthetic_short_rate",
                "terminal_maturity": terminal_maturity,
            },
        }
        return (
            times,
            curve_node_times,
            zero_rate_paths,
            cash_numeraire,
            cube,
            factor_paths,
            self.name,
            model_params,
            raw_swap_rate_paths,
            variance_paths,
            funding_discount_paths,
            raw_swap_rate_paths,
            adapter_swap_rate_paths,
            adapter_diagnostics,
        )

    @classmethod
    def _initial_variances_from_config(
        cls,
        config: Mapping[str, Any],
        *,
        cube,
        coterminal_expiries: np.ndarray,
        terminal_maturity: float,
    ) -> np.ndarray:
        calibration_config = dict(config.get("calibration", {}))
        if "initial_variances" in config and not bool(calibration_config.get("fit_initial_variances", False)):
            return np.asarray(config["initial_variances"], dtype=np.float64)
        fallback = float(config.get("default_initial_normal_vol", 0.01))
        vols = np.asarray(
            [
                cls._surface_normal_vol(cube, expiry=float(expiry), tenor=terminal_maturity - float(expiry), fallback=fallback)
                for expiry in coterminal_expiries
            ],
            dtype=np.float64,
        )
        multiplier = float(calibration_config.get("initial_variance_multiplier", 1.0))
        return multiplier * np.square(vols)

    @staticmethod
    def _surface_normal_vol(cube, *, expiry: float, tenor: float, fallback: float) -> float:
        if cube is None:
            return float(fallback)
        vol = cube.normal_vol_batch(expiry, tenor, None, batch_shape=(1,))
        return float(np.asarray(vol, dtype=np.float64)[0])

    @staticmethod
    def _initial_variance_method(config: Mapping[str, Any], cube) -> str:
        calibration_config = dict(config.get("calibration", {}))
        if "initial_variances" in config and not bool(calibration_config.get("fit_initial_variances", False)):
            return "configured"
        if cube is not None:
            return "swaption_surface_normal_vol_squared"
        return "default_initial_normal_vol_squared"

    @staticmethod
    def _surface_source(config: Mapping[str, Any]) -> str | None:
        market_data = config.get("market_data", {})
        if isinstance(market_data, Mapping) and market_data.get("swaption_surface") is not None:
            return "market_data.swaption_surface"
        if config.get("swaption_surface") is not None:
            return "swaption_surface"
        if config.get("swaption_cube") is not None:
            return "swaption_cube"
        return None

    @staticmethod
    def _vector_config(
        config: Mapping[str, Any],
        key: str,
        size: int,
        *,
        default: float | None = None,
        default_array: np.ndarray | None = None,
    ) -> np.ndarray:
        if key in config and config[key] is not None:
            value = np.asarray(config[key], dtype=np.float64)
        elif default_array is not None:
            value = np.asarray(default_array, dtype=np.float64)
        elif default is not None:
            value = np.full(size, float(default), dtype=np.float64)
        else:
            raise ValueError(f"No default supplied for vector config {key!r}.")
        if value.shape == ():
            value = np.full(size, float(value), dtype=np.float64)
        if value.shape != (size,):
            raise ValueError(f"{key} must have one value per coterminal expiry.")
        return value

    @staticmethod
    def _cash_numeraire_from_synthetic_curve(
        *,
        times: np.ndarray,
        curve_node_times: np.ndarray,
        zero_rate_paths: np.ndarray,
    ) -> np.ndarray:
        n_paths, n_times, _ = zero_rate_paths.shape
        cash_numeraire = np.ones((n_paths, n_times), dtype=np.float64)
        for time_idx in range(1, n_times):
            delta = float(times[time_idx] - times[time_idx - 1])
            if delta <= 0.0:
                cash_numeraire[:, time_idx] = cash_numeraire[:, time_idx - 1]
                continue
            step_discount = discount_factors_batch(
                zero_rate_paths[:, time_idx - 1, :],
                curve_node_times,
                np.asarray([delta], dtype=np.float64),
            )[:, 0]
            growth = np.divide(
                1.0,
                step_discount,
                out=np.ones_like(step_discount),
                where=step_discount > 1.0e-14,
            )
            cash_numeraire[:, time_idx] = cash_numeraire[:, time_idx - 1] * growth
        return cash_numeraire

    @staticmethod
    def _augmented_curve_node_times(
        configured_curve_node_times: np.ndarray,
        *,
        times: np.ndarray,
        coterminal_dates: np.ndarray,
    ) -> np.ndarray:
        residual_tenors = []
        for date in np.asarray(coterminal_dates, dtype=np.float64):
            residual = date - np.asarray(times, dtype=np.float64)
            residual_tenors.append(residual[residual > 1.0e-12])
        if residual_tenors:
            all_nodes = np.concatenate([np.asarray(configured_curve_node_times, dtype=np.float64), *residual_tenors])
        else:
            all_nodes = np.asarray(configured_curve_node_times, dtype=np.float64)
        rounded = np.round(all_nodes[all_nodes > 1.0e-12], 12)
        return np.unique(rounded).astype(np.float64)

    @staticmethod
    def _compatibility_diagnostics(
        *,
        times: np.ndarray,
        curve_node_times: np.ndarray,
        zero_rate_paths: np.ndarray,
        coterminal_expiries: np.ndarray,
        terminal_maturity: float,
        payment_frequency: float,
        swap_rate_paths: np.ndarray,
        funding_discount_to_terminal: np.ndarray,
    ) -> dict[str, float]:
        max_terminal_error = 0.0
        max_coterminal_swap_error = 0.0
        for time_idx, valuation_time in enumerate(times):
            terminal_tenor = terminal_maturity - float(valuation_time)
            if terminal_tenor > 1.0e-12:
                terminal_discount = discount_factors_batch(
                    zero_rate_paths[:, time_idx, :],
                    curve_node_times,
                    np.asarray([terminal_tenor], dtype=np.float64),
                )[..., 0]
                max_terminal_error = max(
                    max_terminal_error,
                    float(np.max(np.abs(terminal_discount - funding_discount_to_terminal[:, time_idx]))),
                )

            for swap_idx, expiry in enumerate(coterminal_expiries):
                expiry = float(expiry)
                if expiry <= valuation_time + 1.0e-12:
                    continue
                payment_times = np.arange(
                    expiry + payment_frequency,
                    terminal_maturity + 1.0e-12,
                    payment_frequency,
                )
                payment_tenors = payment_times - valuation_time
                start_tenor = expiry - valuation_time
                terminal_tenor = terminal_maturity - valuation_time
                payment_dfs = discount_factors_batch(
                    zero_rate_paths[:, time_idx, :],
                    curve_node_times,
                    payment_tenors,
                )
                annuity = swap_annuity_batch(
                    payment_dfs,
                    np.full(payment_tenors.shape[0], payment_frequency, dtype=np.float64),
                )
                start_end = discount_factors_batch(
                    zero_rate_paths[:, time_idx, :],
                    curve_node_times,
                    np.asarray([start_tenor, terminal_tenor], dtype=np.float64),
                )
                reconstructed = par_swap_rate_batch(start_end[..., 0], start_end[..., 1], annuity)
                max_coterminal_swap_error = max(
                    max_coterminal_swap_error,
                    float(np.max(np.abs(reconstructed - swap_rate_paths[:, time_idx, swap_idx]))),
                )
        return {
            "max_terminal_bond_reconstruction_error": max_terminal_error,
            "max_coterminal_swap_reconstruction_error": max_coterminal_swap_error,
        }

    @staticmethod
    def _validate_coterminal_grid(
        coterminal_expiries: np.ndarray,
        terminal_maturity: float,
        payment_frequency: float,
    ) -> None:
        if coterminal_expiries.ndim != 1 or coterminal_expiries.size == 0:
            raise ValueError("coterminal_expiries must be a non-empty one-dimensional array.")
        if not np.all(np.diff(coterminal_expiries) > 1.0e-12):
            raise ValueError("coterminal_expiries must be strictly increasing.")
        if coterminal_expiries[-1] >= terminal_maturity - 1.0e-12:
            raise ValueError("terminal_maturity must be after the last coterminal expiry.")
        grid = np.r_[coterminal_expiries, terminal_maturity]
        accruals = np.diff(grid)
        if not np.allclose(accruals, payment_frequency, atol=1.0e-10, rtol=1.0e-10):
            raise ValueError(
                "SMBM v1 expects coterminal expiries plus terminal maturity to form "
                "a regular payment grid with spacing payment_frequency."
            )

    @staticmethod
    def _initial_discount(
        curve_node_times: np.ndarray,
        initial_zero_rates: np.ndarray,
        maturities: np.ndarray,
    ) -> np.ndarray:
        maturities = np.asarray(maturities, dtype=np.float64)
        zero_rates = np.interp(np.maximum(maturities, 0.0), curve_node_times, initial_zero_rates)
        discount = np.exp(-zero_rates * np.maximum(maturities, 0.0))
        discount = np.asarray(discount, dtype=np.float64)
        discount[maturities <= 0.0] = 1.0
        return discount

    @classmethod
    def _initial_coterminal_swap_rates(
        cls,
        curve_node_times: np.ndarray,
        initial_zero_rates: np.ndarray,
        coterminal_expiries: np.ndarray,
        terminal_maturity: float,
    ) -> np.ndarray:
        grid = np.r_[coterminal_expiries, terminal_maturity]
        discounts = cls._initial_discount(curve_node_times, initial_zero_rates, grid)
        rates = np.empty(coterminal_expiries.shape[0], dtype=np.float64)
        for idx in range(coterminal_expiries.shape[0]):
            payment_discounts = discounts[idx + 1 :]
            accruals = np.diff(grid[idx:])
            annuity = float(swap_annuity_batch(payment_discounts, accruals))
            rates[idx] = float(par_swap_rate_batch(discounts[idx], discounts[-1], annuity))
        return rates

    @staticmethod
    def _brownian_correlation(
        coterminal_expiries: np.ndarray,
        *,
        rate_corr_decay: float,
        variance_corr_decay: float,
        rate_variance_correlation: float,
    ) -> np.ndarray:
        distances = np.abs(coterminal_expiries[:, None] - coterminal_expiries[None, :])
        rate_corr = np.exp(-distances / max(rate_corr_decay, 1.0e-12))
        variance_corr = np.exp(-distances / max(variance_corr_decay, 1.0e-12))
        cross_corr = np.clip(rate_variance_correlation, -0.98, 0.98) * np.sqrt(rate_corr * variance_corr)
        return np.block([[rate_corr, cross_corr], [cross_corr.T, variance_corr]])

    @staticmethod
    def _brownian_cholesky(
        coterminal_expiries: np.ndarray,
        *,
        rate_corr_decay: float,
        variance_corr_decay: float,
        rate_variance_correlation: float,
    ) -> np.ndarray:
        covariance = SwapMarketBergomiOuterModel._brownian_correlation(
            coterminal_expiries,
            rate_corr_decay=rate_corr_decay,
            variance_corr_decay=variance_corr_decay,
            rate_variance_correlation=rate_variance_correlation,
        )
        jitter = 1.0e-12
        for _ in range(8):
            try:
                return np.linalg.cholesky(covariance + jitter * np.eye(covariance.shape[0]))
            except np.linalg.LinAlgError:
                jitter *= 10.0
        eigvals, eigvecs = np.linalg.eigh(covariance)
        clipped = eigvecs @ np.diag(np.maximum(eigvals, 1.0e-10)) @ eigvecs.T
        return np.linalg.cholesky(clipped + 1.0e-10 * np.eye(clipped.shape[0]))

    @staticmethod
    def _ou_variance(mean_reversion: np.ndarray, time: float) -> np.ndarray:
        kappa = np.asarray(mean_reversion, dtype=np.float64)
        t = max(float(time), 0.0)
        return np.where(
            np.abs(kappa) < 1.0e-12,
            t,
            (1.0 - np.exp(-2.0 * kappa * t)) / (2.0 * kappa),
        )

    @classmethod
    def _bergomi_instantaneous_variance(
        cls,
        *,
        initial_variances: np.ndarray,
        vol_of_vol: np.ndarray,
        mean_reversion: np.ndarray,
        factor_values: np.ndarray,
        time: float,
        variance_floor: float,
    ) -> np.ndarray:
        variance_correction = cls._ou_variance(mean_reversion, time)
        exponent = (
            vol_of_vol[None, :] * factor_values
            - 0.5 * (vol_of_vol[None, :] ** 2) * variance_correction[None, :]
        )
        return np.maximum(initial_variances[None, :] * np.exp(exponent), variance_floor)

    @staticmethod
    def _rate_denominator_accruals(accruals: np.ndarray) -> np.ndarray:
        deltas = np.asarray(accruals, dtype=np.float64)
        if deltas.size <= 1:
            return deltas.copy()
        return np.r_[deltas[0], deltas[:-1]]

    @staticmethod
    def _coterminal_annuity_ratio_tails(swap_rates: np.ndarray, accruals: np.ndarray) -> np.ndarray:
        """
        Compute s_t^{i,j} tail annuity ratios from the co-terminal swap rates.

        Returns an array with shape `(n_paths, n_rates, n_rates)`, where entry
        `[p, i, j]` is zero for `j < i` and equals the tail contribution starting
        at payment period `j` for the annuity of the coterminal swap starting at i.
        """

        rates = np.asarray(swap_rates, dtype=np.float64)
        deltas = np.asarray(accruals, dtype=np.float64)
        n_paths, n_rates = rates.shape
        tails = np.zeros((n_paths, n_rates, n_rates), dtype=np.float64)
        rate_accruals = SwapMarketBergomiOuterModel._rate_denominator_accruals(deltas)
        one_plus = 1.0 + rate_accruals[None, :] * rates
        for anchor in range(n_rates):
            terms = []
            product = np.ones(n_paths, dtype=np.float64)
            for payment_period in range(anchor, n_rates):
                if payment_period > anchor:
                    product = product * one_plus[:, payment_period]
                terms.append(deltas[payment_period] * product)
            running_tail = np.zeros(n_paths, dtype=np.float64)
            for local_idx in range(len(terms) - 1, -1, -1):
                running_tail = running_tail + terms[local_idx]
                global_idx = anchor + local_idx
                tails[:, anchor, global_idx] = running_tail
        return tails

    @classmethod
    def _funding_discount_to_terminal(
        cls,
        times: np.ndarray,
        curve_node_times: np.ndarray,
        initial_zero_rates: np.ndarray,
        terminal_maturity: float,
    ) -> np.ndarray:
        p0_terminal = cls._initial_discount(curve_node_times, initial_zero_rates, np.asarray([terminal_maturity]))[0]
        p0_times = cls._initial_discount(curve_node_times, initial_zero_rates, times)
        return np.where(times >= terminal_maturity - 1.0e-12, 1.0, p0_terminal / np.maximum(p0_times, 1.0e-14))

    @classmethod
    def _adapted_zero_rate_paths(
        cls,
        *,
        times: np.ndarray,
        curve_node_times: np.ndarray,
        initial_curve_node_times: np.ndarray,
        initial_zero_rates: np.ndarray,
        coterminal_expiries: np.ndarray,
        terminal_maturity: float,
        payment_frequency: float,
        raw_swap_rate_paths: np.ndarray,
        funding_discount_to_terminal: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        del payment_frequency
        n_paths, n_times, n_tenors = raw_swap_rate_paths.shape
        zero_rate_paths = np.empty((n_paths, n_times, curve_node_times.shape[0]), dtype=np.float64)
        adapter_swap_rate_paths = np.array(raw_swap_rate_paths, copy=True)
        invalid_raw_ladder_count = 0
        constraint_active_count = 0
        max_monotonicity_violation = 0.0
        max_terminal_error = 0.0
        rate_basis_values: list[np.ndarray] = []
        objective_values: list[np.ndarray] = []
        raw_discount_values: list[np.ndarray] = []
        raw_forward_values: list[np.ndarray] = []
        for time_idx, valuation_time in enumerate(times):
            target_maturities = valuation_time + curve_node_times
            deterministic_discount = cls._initial_discount(
                initial_curve_node_times,
                initial_zero_rates,
                target_maturities,
            ) / cls._initial_discount(
                initial_curve_node_times,
                initial_zero_rates,
                np.asarray([valuation_time]),
            )[0]
            discount_paths = np.broadcast_to(deterministic_discount[None, :], (n_paths, curve_node_times.shape[0])).copy()

            active_mask = coterminal_expiries > valuation_time + 1.0e-12
            if np.any(active_mask):
                active_expiries = coterminal_expiries[active_mask]
                active_swaps = raw_swap_rate_paths[:, time_idx, active_mask]
                solved_dates, solved_discounts = cls._bootstrap_active_coterminal_discounts(
                    active_expiries,
                    terminal_maturity,
                    active_swaps,
                    funding_discount_to_terminal[:, time_idx],
                )
                raw_discounts = solved_discounts.copy()
                raw_discount_values.append(raw_discounts.reshape(-1))
                positive_raw = np.all(raw_discounts > 0.0, axis=1)
                if np.any(positive_raw):
                    raw_forwards = -np.diff(np.log(raw_discounts[positive_raw]), axis=1) / np.diff(solved_dates)[None, :]
                    raw_forward_values.append(raw_forwards.reshape(-1))
                discount_increase = np.maximum(np.diff(raw_discounts, axis=1), 0.0)
                max_monotonicity_violation = max(
                    max_monotonicity_violation,
                    float(np.max(discount_increase, initial=0.0)),
                )
                admissible = cls._admissible_discount_ladders(raw_discounts)
                invalid_raw_ladder_count += int(np.count_nonzero(~admissible))
                if np.any(~admissible):
                    adapted = cls._constrained_discount_fit(raw_discounts[~admissible])
                    solved_discounts[~admissible] = adapted
                    constraint_active_count += int(np.count_nonzero(np.abs(adapted - raw_discounts[~admissible]) > 1.0e-12))

                implied_active_swaps = cls._coterminal_rates_from_discounts(solved_dates, solved_discounts)
                active_indices = np.flatnonzero(active_mask)
                adapter_swap_rate_paths[:, time_idx, active_indices] = implied_active_swaps
                basis = implied_active_swaps - active_swaps
                rate_basis_values.append(basis.reshape(-1))
                objective_values.append(np.sum(basis * basis, axis=1))
                max_terminal_error = max(
                    max_terminal_error,
                    float(np.max(np.abs(solved_discounts[:, -1] - funding_discount_to_terminal[:, time_idx]))),
                )
                before_domain = (target_maturities > valuation_time + 1.0e-12) & (
                    target_maturities < solved_dates[0] - 1.0e-12
                )
                if np.any(before_domain):
                    for path_idx in range(n_paths):
                        discount_paths[path_idx, before_domain] = np.exp(
                            np.interp(
                                target_maturities[before_domain],
                                np.asarray([valuation_time, solved_dates[0]], dtype=np.float64),
                                np.log(np.asarray([1.0, max(solved_discounts[path_idx, 0], 1.0e-14)])),
                            )
                        )
                in_domain = (target_maturities >= solved_dates[0] - 1.0e-12) & (
                    target_maturities <= terminal_maturity + 1.0e-12
                )
                if np.any(in_domain):
                    log_discounts = np.log(np.maximum(solved_discounts, 1.0e-14))
                    for path_idx in range(n_paths):
                        discount_paths[path_idx, in_domain] = np.exp(
                            np.interp(target_maturities[in_domain], solved_dates, log_discounts[path_idx])
                        )

            tenors = np.maximum(curve_node_times, 1.0e-14)
            zero_rate_paths[:, time_idx, :] = -np.log(np.maximum(discount_paths, 1.0e-14)) / tenors[None, :]
        if rate_basis_values:
            all_basis = np.concatenate(rate_basis_values)
            abs_basis = np.abs(all_basis)
            all_objectives = np.concatenate(objective_values)
            all_raw_discounts = np.concatenate(raw_discount_values)
            all_raw_forwards = np.concatenate(raw_forward_values) if raw_forward_values else np.asarray([], dtype=np.float64)
        else:
            abs_basis = np.asarray([0.0], dtype=np.float64)
            all_objectives = np.asarray([0.0], dtype=np.float64)
            all_raw_discounts = np.asarray([1.0], dtype=np.float64)
            all_raw_forwards = np.asarray([0.0], dtype=np.float64)
        diagnostics = {
            "adapter_method": "positive_discount_fit",
            "rate_state": "raw_canonical_with_adapter_curve",
            "invalid_raw_ladder_count": int(invalid_raw_ladder_count),
            "constraint_active_count": int(constraint_active_count),
            "max_abs_coterminal_rate_basis": float(np.max(abs_basis)),
            "mean_abs_coterminal_rate_basis": float(np.mean(abs_basis)),
            "q95_abs_coterminal_rate_basis": float(np.quantile(abs_basis, 0.95)),
            "q99_abs_coterminal_rate_basis": float(np.quantile(abs_basis, 0.99)),
            "max_terminal_bond_error": float(max_terminal_error),
            "max_raw_discount_increase": float(max_monotonicity_violation),
            "max_adapter_discount_increase": cls._max_discount_monotonicity_violation(
                zero_rate_paths,
                curve_node_times,
            ),
            "raw_discount_gt_one_count": int(np.count_nonzero(all_raw_discounts > 1.0 + 1.0e-12)),
            "min_raw_discount": float(np.min(all_raw_discounts)),
            "max_raw_discount": float(np.max(all_raw_discounts)),
            "q01_raw_forward_rate": float(np.quantile(all_raw_forwards, 0.01)) if all_raw_forwards.size else 0.0,
            "q99_raw_forward_rate": float(np.quantile(all_raw_forwards, 0.99)) if all_raw_forwards.size else 0.0,
            "min_raw_forward_rate": float(np.min(all_raw_forwards)) if all_raw_forwards.size else 0.0,
            "max_raw_forward_rate": float(np.max(all_raw_forwards)) if all_raw_forwards.size else 0.0,
            "mean_rate_objective": float(np.mean(all_objectives)),
            "max_rate_objective": float(np.max(all_objectives)),
        }
        return zero_rate_paths, adapter_swap_rate_paths, diagnostics

    @staticmethod
    def _admissible_discount_ladders(discounts: np.ndarray) -> np.ndarray:
        discounts = np.asarray(discounts, dtype=np.float64)
        # Negative rates can imply increasing discount factors and P(t, T) > 1.
        # The compatibility adapter should only intervene when the bootstrapped
        # ladder cannot represent positive state prices.
        return np.all(np.isfinite(discounts) & (discounts > 0.0), axis=1)

    @staticmethod
    def _constrained_discount_fit(raw_discounts: np.ndarray) -> np.ndarray:
        """
        Project invalid discount ladders onto positive curves while keeping the
        terminal bond fixed exactly.

        This is the vectorized compatibility fit used when raw SMBM rates cannot
        be represented by a positive single-curve state-price ladder. It does not
        force monotone discount factors because negative forwards are admissible.
        """

        raw = np.asarray(raw_discounts, dtype=np.float64)
        fitted = np.array(raw, copy=True)
        terminal = np.maximum(fitted[:, -1:], 1.0e-12)
        fitted[:, -1:] = terminal
        fitted[:, :-1] = np.maximum(fitted[:, :-1], 1.0e-12)
        return fitted

    @staticmethod
    def _coterminal_rates_from_discounts(dates: np.ndarray, discounts: np.ndarray) -> np.ndarray:
        n_paths, n_dates = discounts.shape
        rates = np.zeros((n_paths, n_dates - 1), dtype=np.float64)
        for idx in range(n_dates - 1):
            accruals = np.diff(dates[idx:])
            annuity = np.sum(accruals[None, :] * discounts[:, idx + 1 :], axis=1)
            rates[:, idx] = (discounts[:, idx] - discounts[:, -1]) / np.maximum(annuity, 1.0e-14)
        return rates

    @staticmethod
    def _max_discount_monotonicity_violation(zero_rate_paths: np.ndarray, curve_node_times: np.ndarray) -> float:
        discounts = np.exp(
            -np.asarray(zero_rate_paths, dtype=np.float64)
            * np.asarray(curve_node_times, dtype=np.float64).reshape((1, 1, -1))
        )
        return float(np.max(np.maximum(np.diff(discounts, axis=-1), 0.0), initial=0.0))

    @staticmethod
    def _bootstrap_active_coterminal_discounts(
        active_expiries: np.ndarray,
        terminal_maturity: float,
        active_swap_rates: np.ndarray,
        terminal_discount: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        dates = np.r_[active_expiries, terminal_maturity]
        n_paths = active_swap_rates.shape[0]
        discounts = np.empty((n_paths, dates.shape[0]), dtype=np.float64)
        discounts[:, -1] = np.maximum(terminal_discount, 1.0e-12)
        for idx in range(active_expiries.shape[0] - 1, -1, -1):
            accruals = np.diff(dates[idx:])
            annuity_tail = np.sum(accruals[None, :] * discounts[:, idx + 1 :], axis=1)
            discounts[:, idx] = discounts[:, -1] + active_swap_rates[:, idx] * annuity_tail
        return dates, discounts
