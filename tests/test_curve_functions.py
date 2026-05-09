from __future__ import annotations

import numpy as np

from rates_hedging.core.curves import (
    discount_factors_batch,
    forward_rates_from_discount_factors,
    interpolate_zero_rates_batch,
)


def test_flat_zero_curve_discount_factors() -> None:
    zero_rates = np.full((3, 4), 0.03)
    node_times = np.array([0.25, 0.5, 1.0, 2.0])
    target_times = np.array([0.0, 1.0, 2.0])
    discount = discount_factors_batch(zero_rates, node_times, target_times)
    expected = np.exp(-0.03 * target_times)
    np.testing.assert_allclose(discount, np.broadcast_to(expected, discount.shape))


def test_discount_factors_decrease_with_maturity_for_positive_rates() -> None:
    zero_rates = np.array([[0.02, 0.025, 0.03, 0.035]])
    node_times = np.array([0.25, 0.5, 1.0, 2.0])
    target_times = np.array([0.25, 0.5, 1.0, 2.0])
    discount = discount_factors_batch(zero_rates, node_times, target_times)
    assert np.all(np.diff(discount[0]) < 0.0)


def test_interpolation_shape_and_values() -> None:
    zero_rates = np.array([[0.02, 0.04]])
    node_times = np.array([1.0, 3.0])
    target_times = np.array([1.0, 2.0, 3.0])
    interpolated = interpolate_zero_rates_batch(zero_rates, node_times, target_times)
    np.testing.assert_allclose(interpolated, np.array([[0.02, 0.03, 0.04]]))


def test_forward_rates_consistent_with_flat_discount_curve() -> None:
    rate = 0.03
    df_start = np.exp(-rate * 1.0)
    df_end = np.exp(-rate * 2.0)
    forward = forward_rates_from_discount_factors(df_start, df_end, 1.0)
    expected = np.exp(rate) - 1.0
    np.testing.assert_allclose(forward, expected)


def test_curve_math_preserves_leading_scenario_axis() -> None:
    zero_rates = np.array(
        [
            [[0.02, 0.03], [0.025, 0.035]],
            [[0.021, 0.031], [0.026, 0.036]],
        ]
    )
    node_times = np.array([1.0, 3.0])
    target_times = np.array([1.0, 2.0, 3.0])

    interpolated = interpolate_zero_rates_batch(zero_rates, node_times, target_times)
    discount = discount_factors_batch(zero_rates, node_times, target_times)

    assert interpolated.shape == (2, 2, 3)
    assert discount.shape == (2, 2, 3)
    np.testing.assert_allclose(interpolated[0, 0], np.array([0.02, 0.025, 0.03]))
    np.testing.assert_allclose(
        discount[1, 1],
        np.exp(-np.array([0.026, 0.031, 0.036]) * target_times),
    )
