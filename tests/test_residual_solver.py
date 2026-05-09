from __future__ import annotations

import numpy as np

from rates_hedging.core.market_state import MarketScenarioBatch
from rates_hedging.hedges.overlays.exposure_solver import active_overlay_mask, solve_scaled_ridge_least_squares
from rates_hedging.models.inner.bumping import (
    ScenarioBundle,
    ScenarioGroup,
    ScenarioPairDefinition,
    scenario_exposure_set,
)


def test_scenario_exposure_set_scales_by_bump_size() -> None:
    state = MarketScenarioBatch(
        time=0.0,
        path_indices=np.arange(3, dtype=np.int64),
        curve_node_times=np.array([1.0], dtype=np.float64),
        zero_rates=np.zeros((5, 3, 1), dtype=np.float64),
        cash_numeraire=np.ones((5, 3), dtype=np.float64),
        scenario_family="rates",
        scenario_names=("base", "up1", "down1", "up2", "down2"),
    )
    group = ScenarioGroup(
        family="rates",
        state=state,
        pairs=(
            ScenarioPairDefinition(
                family="rates",
                name="parallel_zero_rate",
                kind="parallel_zero_rate",
                coordinate=None,
                up_index=1,
                down_index=2,
                size=0.1,
            ),
            ScenarioPairDefinition(
                family="rates",
                name="key_rate_1",
                kind="key_rate_zero_rate",
                coordinate=1.0,
                up_index=3,
                down_index=4,
                size=0.2,
            ),
        ),
        reuse_random_streams=True,
    )
    values = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
            [-1.0, -2.0, -3.0],
            [4.0, 5.0, 6.0],
            [-4.0, -5.0, -6.0],
        ],
        dtype=np.float64,
    )

    exposure_set = scenario_exposure_set(values, group)
    assert exposure_set.names == ("parallel_zero_rate", "key_rate_1")
    np.testing.assert_allclose(
        exposure_set.raw_exposures,
        np.array([[10.0, 20.0], [20.0, 25.0], [30.0, 30.0]], dtype=np.float64),
    )
    np.testing.assert_allclose(
        exposure_set.pnl_exposures,
        np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype=np.float64),
    )


def test_active_overlay_mask_drops_dead_and_flat_instruments() -> None:
    end_times = np.array([2.0, 0.99, 5.0], dtype=np.float64)
    exposure_norm = np.array([1.0, 2.0, 0.0], dtype=np.float64)
    mtm_abs = np.array([10.0, 10.0, 0.0], dtype=np.float64)

    active = active_overlay_mask(
        end_times=end_times,
        time=1.0,
        exposure_norm=exposure_norm,
        mtm_abs=mtm_abs,
        min_time_to_maturity=0.05,
        exposure_norm_floor=1.0e-8,
        mtm_floor=1.0e-8,
    )

    assert active.tolist() == [True, False, False]


def test_scaled_ridge_solver_stays_finite_on_rank_deficient_overlay() -> None:
    residual_pnl = np.array(
        [
            1.794775207071219e7,
            -5.33003475907e4,
            -8.90629764760911e6,
            1.345365843082967e7,
            1.345365843082967e7,
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )
    hedge_pnl_exposures = np.array(
        [
            [
                -1.49207746e8,
                0.0,
                -1.49998036e6,
                -7.38538824e7,
                -7.38538824e7,
                0.0,
                0.0,
            ]
        ],
        dtype=np.float64,
    )

    positions, diagnostics = solve_scaled_ridge_least_squares(
        residual_pnl=residual_pnl,
        hedge_pnl_exposures=hedge_pnl_exposures,
        ridge=1.0e-4,
    )

    assert np.all(np.isfinite(positions))
    assert abs(float(positions[0])) < 1.0
    assert diagnostics.effective_rank == 1
    assert diagnostics.post_fit_scaled_residual_norm < diagnostics.scaled_residual_norm
