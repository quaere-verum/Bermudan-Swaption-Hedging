from __future__ import annotations

import numpy as np

from rates_hedging.accounting.engine import (
    accrue_cash,
    apply_coupon_cashflows,
    execute_rebalance,
    initialize_accounting_state,
    portfolio_wealth,
)
from rates_hedging.accounting.transaction_costs import ProportionalTransactionCostModel


def test_buying_instrument_reduces_cash() -> None:
    state = initialize_accounting_state(n_paths=2, n_instruments=1)
    state.cash[:] = 100.0
    execute_rebalance(
        state,
        target_positions=np.array([[1.0], [2.0]]),
        hedge_values=np.array([[10.0], [10.0]]),
        tc_model=ProportionalTransactionCostModel(rate=0.0),
    )
    np.testing.assert_allclose(state.cash, np.array([90.0, 80.0]))


def test_selling_instrument_increases_cash() -> None:
    state = initialize_accounting_state(n_paths=1, n_instruments=1)
    state.positions[:] = np.array([[2.0]])
    execute_rebalance(
        state,
        target_positions=np.array([[0.0]]),
        hedge_values=np.array([[10.0]]),
        tc_model=ProportionalTransactionCostModel(rate=0.0),
    )
    np.testing.assert_allclose(state.cash, np.array([20.0]))


def test_cash_accrual_matches_numeraire_ratio() -> None:
    state = initialize_accounting_state(n_paths=1, n_instruments=0)
    state.cash[:] = 100.0
    accrue_cash(state, np.array([1.0]), np.array([1.05]))
    np.testing.assert_allclose(state.cash, np.array([105.0]))


def test_transaction_costs_reduce_wealth() -> None:
    state = initialize_accounting_state(n_paths=1, n_instruments=1)
    state.cash[:] = 100.0
    execute_rebalance(
        state,
        target_positions=np.array([[1.0]]),
        hedge_values=np.array([[10.0]]),
        tc_model=ProportionalTransactionCostModel(rate=0.1),
    )
    wealth = portfolio_wealth(state.cash, state.positions, np.array([[10.0]]))
    assert wealth[0] < 100.0


def test_coupon_cashflows_are_credited_once() -> None:
    state = initialize_accounting_state(n_paths=1, n_instruments=1)
    state.positions[:] = np.array([[2.0]])
    apply_coupon_cashflows(state, np.array([[5.0]]))
    np.testing.assert_allclose(state.cash, np.array([10.0]))


def test_no_hedge_with_zero_payoff_leaves_accrued_premium() -> None:
    state = initialize_accounting_state(n_paths=1, n_instruments=0)
    state.cash[:] = 100.0
    accrue_cash(state, np.array([1.0]), np.array([1.02]))
    np.testing.assert_allclose(state.cash, np.array([102.0]))
