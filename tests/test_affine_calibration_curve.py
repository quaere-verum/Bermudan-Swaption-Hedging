from __future__ import annotations

import numpy as np

from rates_hedging.core.curves import discount_factors_batch, interpolate_zero_rates_batch
from rates_hedging.core.market_state import MarketStateBatch
from rates_hedging.models.inner.affine_gaussian import CalibrationCurveBatch


def test_calibration_curve_batch_matches_curve_math_for_2d_inputs() -> None:
    node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0], dtype=np.float64)
    zero_rates = np.array(
        [
            [0.02, 0.021, 0.022, 0.024, 0.026],
            [0.03, 0.031, 0.032, 0.034, 0.036],
        ],
        dtype=np.float64,
    )
    targets = np.array([0.3, 0.75, 3.0], dtype=np.float64)
    curve = CalibrationCurveBatch(node_times=node_times, zero_rates=zero_rates)

    np.testing.assert_allclose(curve.interpolate(targets), interpolate_zero_rates_batch(zero_rates, node_times, targets))
    np.testing.assert_allclose(curve.discount_factors(targets), discount_factors_batch(zero_rates, node_times, targets))
    assert curve.instantaneous_forward(1.0).shape == (2,)


def test_calibration_curve_batch_preserves_3d_leading_dimensions() -> None:
    node_times = np.array([0.25, 0.5, 1.0, 2.0, 5.0], dtype=np.float64)
    zero_rates = np.broadcast_to(
        np.array([0.02, 0.021, 0.022, 0.024, 0.026], dtype=np.float64),
        (3, 4, 5),
    ).copy()
    zero_rates += np.linspace(0.0, 0.003, 12, dtype=np.float64).reshape(3, 4, 1)
    curve = CalibrationCurveBatch(node_times=node_times, zero_rates=zero_rates)

    discounts = curve.discount_factors(np.array([1.0, 4.0], dtype=np.float64))
    forwards = curve.instantaneous_forward(2.0)
    flat_curve, leading_shape = curve.flatten()

    assert discounts.shape == (3, 4, 2)
    assert forwards.shape == (3, 4)
    assert leading_shape == (3, 4)
    assert flat_curve.zero_rates.shape == (12, 5)


def test_calibration_curve_batch_falls_back_to_observed_zero_rates() -> None:
    node_times = np.array([0.25, 0.5, 1.0], dtype=np.float64)
    zero_rates = np.full((2, 3), 0.03, dtype=np.float64)
    state = MarketStateBatch(
        time=0.0,
        path_indices=np.arange(2),
        curve_node_times=node_times,
        zero_rates=zero_rates,
        cash_numeraire=np.ones(2),
    )

    curve = CalibrationCurveBatch.from_state(state)

    np.testing.assert_allclose(curve.node_times, node_times)
    np.testing.assert_allclose(curve.zero_rates, zero_rates)
