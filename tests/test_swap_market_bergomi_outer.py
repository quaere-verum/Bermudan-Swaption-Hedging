from __future__ import annotations

import numpy as np

from rates_hedging.core.artifacts import load_artifacts
from rates_hedging.core.curves import discount_factors_batch, par_swap_rate_batch, swap_annuity_batch
from rates_hedging.instruments.bermudan import BermudanSwaption
from rates_hedging.instruments.swap import VanillaSwap
from rates_hedging.models.inner.deterministic_curve import DeterministicCurvePricingModel
from rates_hedging.models.outer.realized_pricing import SmbmRealizedPricingModel
from rates_hedging.models.outer.swap_market_bergomi import SwapMarketBergomiOuterModel


def _small_smbm_config(seed: int = 7) -> dict:
    return {
        "scenario_id": "test_smbm",
        "n_paths": 8,
        "seed": seed,
        "times": {"start": 0.0, "end": 5.0, "dt": 1.0},
        "curve_node_times": [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0],
        "initial_zero_rates": [0.03] * 8,
        "coterminal_expiries": [1.0, 2.0, 3.0, 4.0],
        "terminal_maturity": 5.0,
        "payment_frequency": 1.0,
        "initial_variances": [0.0001] * 4,
        "vol_of_vol": [0.7] * 4,
        "variance_mean_reversion": [1.0] * 4,
        "rate_vol_scales": [1.0] * 4,
        "rate_correlation_decay": 4.0,
        "variance_correlation_decay": 4.0,
        "rate_variance_correlation": -0.35,
        "swaption_cube": {"type": "constant_normal", "normal_vol": 0.01},
    }


def _unpack_smbm_paths(generated: tuple) -> dict[str, object]:
    return {
        "times": generated[0],
        "curve_node_times": generated[1],
        "zero_rate_paths": generated[2],
        "cash_numeraire": generated[3],
        "factor_paths": generated[5],
        "swap_rate_paths": generated[8],
        "variance_paths": generated[9],
        "funding_discount_to_terminal": generated[10],
        "raw_swap_rate_paths": generated[11] if len(generated) > 11 else None,
        "adapter_swap_rate_paths": generated[12] if len(generated) > 13 else None,
        "adapter_diagnostics": generated[13] if len(generated) > 13 else generated[12] if len(generated) > 12 else None,
    }


def _discounts_from_zero_paths(zero_rates: np.ndarray, curve_node_times: np.ndarray) -> np.ndarray:
    tenor_shape = (1,) * (zero_rates.ndim - 1) + (curve_node_times.shape[0],)
    return np.exp(-zero_rates * curve_node_times.reshape(tenor_shape))


def _terminal_relative_discounts(
    swap_rates: np.ndarray,
    active_expiries: np.ndarray,
    terminal_maturity: float,
) -> np.ndarray:
    dates, discounts = SwapMarketBergomiOuterModel._bootstrap_active_coterminal_discounts(
        np.asarray(active_expiries, dtype=np.float64),
        terminal_maturity,
        np.asarray(swap_rates, dtype=np.float64),
        np.ones(np.asarray(swap_rates).shape[0], dtype=np.float64),
    )
    del dates
    return discounts


def test_smbm_cash_numeraire_uses_pathwise_synthetic_short_rate() -> None:
    model = SwapMarketBergomiOuterModel()
    paths = _unpack_smbm_paths(model.generate_paths(_small_smbm_config()))
    times = np.asarray(paths["times"])
    curve_node_times = np.asarray(paths["curve_node_times"])
    zero_rate_paths = np.asarray(paths["zero_rate_paths"])
    cash_numeraire = np.asarray(paths["cash_numeraire"])

    for time_idx in range(1, times.shape[0]):
        delta = times[time_idx] - times[time_idx - 1]
        step_discount = discount_factors_batch(
            zero_rate_paths[:, time_idx - 1, :],
            curve_node_times,
            np.asarray([delta]),
        )[:, 0]
        expected_growth = 1.0 / step_discount
        actual_growth = cash_numeraire[:, time_idx] / cash_numeraire[:, time_idx - 1]
        np.testing.assert_allclose(actual_growth, expected_growth, rtol=1.0e-12, atol=1.0e-12)


def test_smbm_synthetic_curves_have_positive_discount_factors() -> None:
    model = SwapMarketBergomiOuterModel()
    paths = _unpack_smbm_paths(model.generate_paths(_small_smbm_config(seed=17)))
    discounts = _discounts_from_zero_paths(
        np.asarray(paths["zero_rate_paths"]),
        np.asarray(paths["curve_node_times"]),
    )

    assert np.isfinite(discounts).all()
    assert np.all(discounts > 0.0)
    assert np.all(discounts < 10.0)


def test_smbm_negative_rate_compatible_adapter_keeps_positive_discount_curves() -> None:
    config = _small_smbm_config(seed=19)
    config["rate_floor"] = 0.0
    model = SwapMarketBergomiOuterModel()
    paths = _unpack_smbm_paths(model.generate_paths(config))
    discounts = _discounts_from_zero_paths(
        np.asarray(paths["zero_rate_paths"]),
        np.asarray(paths["curve_node_times"]),
    )

    assert np.all(discounts > 0.0)


def test_smbm_terminal_bond_anchor_matches_synthetic_curve() -> None:
    config = _small_smbm_config(seed=23)
    model = SwapMarketBergomiOuterModel()
    paths = _unpack_smbm_paths(model.generate_paths(config))
    times = np.asarray(paths["times"])
    curve_node_times = np.asarray(paths["curve_node_times"])
    zero_rate_paths = np.asarray(paths["zero_rate_paths"])
    funding_discount_to_terminal = np.asarray(paths["funding_discount_to_terminal"])
    terminal = float(config["terminal_maturity"])

    for time_idx, valuation_time in enumerate(times[:-1]):
        terminal_tenor = terminal - float(valuation_time)
        terminal_discount = discount_factors_batch(
            zero_rate_paths[:, time_idx, :],
            curve_node_times,
            np.asarray([terminal_tenor]),
        )[..., 0]
        np.testing.assert_allclose(
            terminal_discount,
            funding_discount_to_terminal[:, time_idx],
            rtol=2.0e-12,
            atol=2.0e-12,
        )


def test_smbm_augmented_grid_exactly_supports_monthly_coterminal_tenors() -> None:
    config = _small_smbm_config(seed=1)
    config["n_paths"] = 64
    config["times"]["dt"] = 1.0 / 12.0
    paths = _unpack_smbm_paths(SwapMarketBergomiOuterModel().generate_paths(config))
    times = np.asarray(paths["times"])
    curve_node_times = np.asarray(paths["curve_node_times"])
    coterminal_dates = np.r_[config["coterminal_expiries"], config["terminal_maturity"]]

    for date in coterminal_dates:
        required = date - times
        required = required[required > 1.0e-12]
        assert np.all(np.isin(np.round(required, 12), np.round(curve_node_times, 12)))


def test_smbm_monthly_artifact_reports_near_zero_reconstruction_errors() -> None:
    config = _small_smbm_config(seed=1)
    config["n_paths"] = 64
    config["times"]["dt"] = 1.0 / 12.0
    generated = SwapMarketBergomiOuterModel().generate_paths(config)
    model_params = generated[7]
    diagnostics = model_params["compatibility_diagnostics"]

    assert diagnostics["max_terminal_bond_reconstruction_error"] < 1.0e-10
    assert diagnostics["max_coterminal_swap_reconstruction_error"] < 1.0e-10


def test_smbm_paths_are_reproducible_and_finite() -> None:
    model = SwapMarketBergomiOuterModel()
    first = model.generate_paths(_small_smbm_config(seed=11))
    second = model.generate_paths(_small_smbm_config(seed=11))

    for first_array, second_array in zip((first[2], first[3], first[8], first[9], first[10]), (second[2], second[3], second[8], second[9], second[10]), strict=True):
        assert np.isfinite(first_array).all()
        np.testing.assert_allclose(first_array, second_array)


def test_smbm_exposes_zero_affine_compatibility_factor() -> None:
    model = SwapMarketBergomiOuterModel()
    paths = _unpack_smbm_paths(model.generate_paths(_small_smbm_config(seed=27)))
    factor_paths = np.asarray(paths["factor_paths"])

    assert factor_paths.shape == (8, 6, 1)
    np.testing.assert_allclose(factor_paths, 0.0)


def test_smbm_variance_state_stays_positive_and_bounded() -> None:
    model = SwapMarketBergomiOuterModel()
    paths = _unpack_smbm_paths(model.generate_paths(_small_smbm_config(seed=29)))
    variances = np.asarray(paths["variance_paths"])

    assert np.isfinite(variances).all()
    assert np.all(variances > 0.0)
    assert np.quantile(variances, 0.999) < 0.05


def test_smbm_adapter_preserves_raw_paths_and_reports_basis() -> None:
    config = _small_smbm_config(seed=1)
    config["n_paths"] = 64
    config["times"]["dt"] = 1.0 / 12.0
    paths = _unpack_smbm_paths(SwapMarketBergomiOuterModel().generate_paths(config))
    raw_paths = np.asarray(paths["raw_swap_rate_paths"])
    canonical_paths = np.asarray(paths["swap_rate_paths"])
    adapter_paths = np.asarray(paths["adapter_swap_rate_paths"])
    diagnostics = paths["adapter_diagnostics"]

    assert raw_paths.shape == canonical_paths.shape == adapter_paths.shape
    np.testing.assert_allclose(canonical_paths, raw_paths)
    assert diagnostics["rate_state"] == "raw_canonical_with_adapter_curve"
    assert diagnostics["invalid_raw_ladder_count"] == 0
    assert diagnostics["max_abs_coterminal_rate_basis"] < 1.0e-12
    assert diagnostics["raw_discount_gt_one_count"] > 0
    np.testing.assert_allclose(
        np.max(np.abs(adapter_paths - raw_paths)),
        diagnostics["max_abs_coterminal_rate_basis"],
    )


def test_smbm_adapter_only_floors_nonpositive_raw_discounts() -> None:
    raw = np.asarray([[1.1, -0.2, 0.95], [1.2, 1.1, 0.9]], dtype=np.float64)

    admissible = SwapMarketBergomiOuterModel._admissible_discount_ladders(raw)
    fitted = SwapMarketBergomiOuterModel._constrained_discount_fit(raw[~admissible])

    assert admissible.tolist() == [False, True]
    np.testing.assert_allclose(fitted[0, [0, 2]], raw[0, [0, 2]])
    assert fitted[0, 1] > 0.0


def test_smbm_synthetic_curve_reproduces_initial_coterminal_swaps() -> None:
    config = _small_smbm_config()
    model = SwapMarketBergomiOuterModel()
    paths = _unpack_smbm_paths(model.generate_paths(config))
    curve_node_times = np.asarray(paths["curve_node_times"])
    zero_rate_paths = np.asarray(paths["zero_rate_paths"])
    swap_rate_paths = np.asarray(paths["adapter_swap_rate_paths"])

    zero_rates_t0 = zero_rate_paths[:, 0, :]
    swap_rates_t0 = swap_rate_paths[:, 0, :]
    terminal = float(config["terminal_maturity"])
    for swap_idx, expiry in enumerate(config["coterminal_expiries"]):
        payment_times = np.arange(float(expiry) + 1.0, terminal + 1.0e-12, 1.0)
        payment_dfs = discount_factors_batch(zero_rates_t0, curve_node_times, payment_times)
        annuity = swap_annuity_batch(payment_dfs, np.ones(payment_times.shape[0]))
        start_end = discount_factors_batch(zero_rates_t0, curve_node_times, np.asarray([expiry, terminal]))
        reconstructed = par_swap_rate_batch(start_end[..., 0], start_end[..., 1], annuity)
        np.testing.assert_allclose(reconstructed, swap_rates_t0[:, swap_idx], rtol=2.0e-12, atol=2.0e-12)


def test_smbm_synthetic_curve_reproduces_active_coterminal_swaps_through_time() -> None:
    config = _small_smbm_config(seed=31)
    model = SwapMarketBergomiOuterModel()
    paths = _unpack_smbm_paths(model.generate_paths(config))
    times = np.asarray(paths["times"])
    curve_node_times = np.asarray(paths["curve_node_times"])
    zero_rate_paths = np.asarray(paths["zero_rate_paths"])
    swap_rate_paths = np.asarray(paths["adapter_swap_rate_paths"])
    terminal = float(config["terminal_maturity"])

    for time_idx, valuation_time in enumerate(times[:-1]):
        zero_rates = zero_rate_paths[:, time_idx, :]
        for swap_idx, expiry in enumerate(config["coterminal_expiries"]):
            expiry = float(expiry)
            if expiry <= valuation_time + 1.0e-12:
                continue
            payment_tenors = np.arange(expiry + 1.0, terminal + 1.0e-12, 1.0) - valuation_time
            start_tenor = expiry - valuation_time
            terminal_tenor = terminal - valuation_time
            payment_dfs = discount_factors_batch(zero_rates, curve_node_times, payment_tenors)
            annuity = swap_annuity_batch(payment_dfs, np.ones(payment_tenors.shape[0]))
            start_end = discount_factors_batch(
                zero_rates,
                curve_node_times,
                np.asarray([start_tenor, terminal_tenor]),
            )
            reconstructed = par_swap_rate_batch(start_end[..., 0], start_end[..., 1], annuity)
            np.testing.assert_allclose(
                reconstructed,
                swap_rate_paths[:, time_idx, swap_idx],
                rtol=1.0e-10,
                atol=1.0e-10,
            )


def test_smbm_brownian_correlation_matrix_is_positive_semidefinite() -> None:
    config = _small_smbm_config()
    expiries = np.asarray(config["coterminal_expiries"], dtype=np.float64)
    chol = SwapMarketBergomiOuterModel._brownian_cholesky(
        expiries,
        rate_corr_decay=float(config["rate_correlation_decay"]),
        variance_corr_decay=float(config["variance_correlation_decay"]),
        rate_variance_correlation=float(config["rate_variance_correlation"]),
    )
    covariance = chol @ chol.T
    eigenvalues = np.linalg.eigvalsh(covariance)

    assert np.all(eigenvalues > 0.0)
    np.testing.assert_allclose(np.diag(covariance), 1.0, rtol=1.0e-10, atol=1.0e-10)


def test_smbm_annuity_ratio_tails_match_bootstrapped_annuity_ratios() -> None:
    rates = np.asarray([[0.03, 0.031, 0.032, 0.033]], dtype=np.float64)
    accruals = np.ones(4, dtype=np.float64)
    discounts = _terminal_relative_discounts(rates, np.asarray([1.0, 2.0, 3.0, 4.0]), 5.0)
    tails = SwapMarketBergomiOuterModel._coterminal_annuity_ratio_tails(rates, accruals)

    for idx in range(4):
        expected_annuity_ratio = np.sum(accruals[idx:] * discounts[:, idx + 1 :], axis=1)
        np.testing.assert_allclose(tails[:, idx, idx], expected_annuity_ratio, rtol=1.0e-12, atol=1.0e-12)


def test_smbm_zero_vol_paths_are_static_and_adapter_basis_free() -> None:
    config = _small_smbm_config(seed=47)
    config["initial_variances"] = [0.0] * 4
    config["variance_floor"] = 0.0
    paths = _unpack_smbm_paths(SwapMarketBergomiOuterModel().generate_paths(config))
    swap_rates = np.asarray(paths["swap_rate_paths"])
    adapter_rates = np.asarray(paths["adapter_swap_rate_paths"])
    diagnostics = paths["adapter_diagnostics"]

    np.testing.assert_allclose(swap_rates, np.broadcast_to(swap_rates[:, :1, :], swap_rates.shape))
    np.testing.assert_allclose(adapter_rates, swap_rates, atol=1.0e-12)
    assert diagnostics["max_abs_coterminal_rate_basis"] < 1.0e-12


def test_smbm_physical_drift_moves_expected_swap_rates() -> None:
    config = _small_smbm_config(seed=53)
    config["n_paths"] = 12000
    config["times"] = {"start": 0.0, "end": 1.0, "dt": 1.0}
    config["initial_variances"] = [0.0] * 4
    config["variance_floor"] = 0.0
    config["physical_drift"] = {
        "rate_mean_reversion": [0.0] * 4,
        "swap_rate_drift": [0.001, -0.0005, 0.0, 0.00025],
        "variance_factor_drift": [0.0] * 4,
    }
    paths = _unpack_smbm_paths(SwapMarketBergomiOuterModel().generate_paths(config))
    swap_rates = np.asarray(paths["swap_rate_paths"])
    expected = swap_rates[:, 0, :] + np.asarray(config["physical_drift"]["swap_rate_drift"])[None, :]

    np.testing.assert_allclose(swap_rates[:, 1, :], expected, rtol=1.0e-12, atol=1.0e-12)
    assert paths["adapter_diagnostics"] is not None


def test_smbm_artifact_roundtrip_exposes_raw_state(tmp_path) -> None:
    model = SwapMarketBergomiOuterModel()
    artifact_dir = tmp_path / "artifacts"
    artifacts = model.generate_artifacts(_small_smbm_config(seed=13), artifact_dir, mode="regenerate")
    loaded = load_artifacts(artifact_dir)

    assert loaded.model_name == "swap_market_bergomi"
    assert loaded.coterminal_swap_rate_paths is not None
    assert loaded.raw_coterminal_swap_rate_paths is not None
    assert loaded.adapter_coterminal_swap_rate_paths is not None
    assert loaded.bergomi_variance_paths is not None
    assert loaded.funding_discount_to_terminal is not None
    np.testing.assert_allclose(loaded.coterminal_swap_rate_paths, artifacts.coterminal_swap_rate_paths)
    np.testing.assert_allclose(loaded.raw_coterminal_swap_rate_paths, artifacts.raw_coterminal_swap_rate_paths)
    np.testing.assert_allclose(
        loaded.adapter_coterminal_swap_rate_paths,
        artifacts.adapter_coterminal_swap_rate_paths,
    )
    assert loaded.metadata["adapter_diagnostics"]["rate_state"] == "raw_canonical_with_adapter_curve"
    state = loaded.state_batch(0)
    assert state.coterminal_swap_rates is not None
    assert state.adapter_coterminal_swap_rates is not None
    assert state.bergomi_variances is not None
    assert state.funding_discount_to_terminal is not None
    assert state.factor_values is not None
    assert state.coterminal_swap_rates.shape == (loaded.zero_rate_paths.shape[0], 4)
    assert state.factor_values.shape == (loaded.zero_rate_paths.shape[0], 1)


def test_smbm_realized_pricer_values_coterminal_par_swap_from_raw_rates(tmp_path) -> None:
    config = _small_smbm_config(seed=41)
    artifacts = SwapMarketBergomiOuterModel().generate_artifacts(config, tmp_path / "artifacts_par_swap", mode="regenerate")
    state = artifacts.state_batch(0)
    raw_rate = float(state.coterminal_swap_rates[0, 0])
    swap = VanillaSwap(
        instrument_id="coterminal_1y_5y",
        effective_time=1.0,
        maturity_time=5.0,
        fixed_rate=raw_rate,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=True,
    )
    realized = SmbmRealizedPricingModel(DeterministicCurvePricingModel())

    values = realized.value_batch(swap, state.time, state)

    np.testing.assert_allclose(values, 0.0, atol=1.0e-8)


def test_smbm_bermudan_realized_settlement_uses_raw_coterminal_rate(tmp_path) -> None:
    config = _small_smbm_config(seed=43)
    artifacts = SwapMarketBergomiOuterModel().generate_artifacts(config, tmp_path / "artifacts_bermudan", mode="regenerate")
    state = artifacts.state_batch(1)
    raw_rates = state.coterminal_swap_rates[:, 0]
    strike = float(np.median(raw_rates))
    underlying = VanillaSwap(
        instrument_id="underlying",
        effective_time=1.0,
        maturity_time=5.0,
        fixed_rate=strike,
        notional=1_000_000.0,
        payment_frequency=1.0,
        payer=False,
    )
    target = BermudanSwaption(
        instrument_id="receiver_bermudan",
        exercise_times=np.asarray([1.0]),
        underlying_swap=underlying,
        option_type="receiver",
    )
    fallback = DeterministicCurvePricingModel()
    realized = SmbmRealizedPricingModel(fallback)

    settlement = target.settlement_value_batch(state.time, state, realized)
    expected = np.maximum(
        underlying.notional * fallback.annuity_batch(state.time, state, underlying) * (strike - raw_rates),
        0.0,
    )

    np.testing.assert_allclose(settlement, expected, rtol=1.0e-12, atol=1.0e-8)
