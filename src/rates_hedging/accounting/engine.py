from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rates_hedging.accounting.transaction_costs import TransactionCostModel


@dataclass
class AccountingState:
    cash: np.ndarray
    positions: np.ndarray
    total_transaction_costs: np.ndarray
    n_rebalances: np.ndarray


def initialize_accounting_state(n_paths: int, n_instruments: int) -> AccountingState:
    """Create zero-initialized vectorized accounting state."""

    return AccountingState(
        cash=np.zeros(n_paths, dtype=np.float64),
        positions=np.zeros((n_paths, n_instruments), dtype=np.float64),
        total_transaction_costs=np.zeros(n_paths, dtype=np.float64),
        n_rebalances=np.zeros(n_paths, dtype=np.int64),
    )


def execute_rebalance(
    state: AccountingState,
    target_positions: np.ndarray,
    hedge_values: np.ndarray,
    tc_model: TransactionCostModel,
) -> None:
    """Apply rebalancing trades to cash and positions."""

    trades = target_positions - state.positions
    trade_values = trades * hedge_values
    transaction_costs = tc_model.cost_batch(trade_values)
    state.cash -= trade_values.sum(axis=1)
    state.cash -= transaction_costs
    state.positions = target_positions
    state.total_transaction_costs += transaction_costs
    state.n_rebalances += np.any(np.abs(trades) > 1.0e-12, axis=1).astype(np.int64)


def accrue_cash(
    state: AccountingState,
    numeraire_current: np.ndarray,
    numeraire_next: np.ndarray,
) -> None:
    """Accrue the cash account using the numeraire ratio."""

    ratio = np.divide(
        numeraire_next,
        numeraire_current,
        out=np.ones_like(numeraire_next),
        where=np.abs(numeraire_current) > 1.0e-14,
    )
    state.cash *= ratio


def apply_coupon_cashflows(state: AccountingState, coupon_matrix: np.ndarray) -> None:
    """Credit coupon cashflows from hedge positions to the cash account."""

    state.cash += (state.positions * coupon_matrix).sum(axis=1)


def portfolio_wealth(cash: np.ndarray, positions: np.ndarray, hedge_values: np.ndarray) -> np.ndarray:
    """Compute total portfolio wealth."""

    return cash + (positions * hedge_values).sum(axis=1)
