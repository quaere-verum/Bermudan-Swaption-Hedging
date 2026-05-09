from __future__ import annotations

import numpy as np


def expected_shortfall(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Compute expected shortfall of losses at confidence level alpha."""

    threshold = np.quantile(losses, alpha)
    tail = losses[losses >= threshold]
    if tail.size == 0:
        return float(threshold)
    return float(np.mean(tail))


def compute_hedging_metrics(
    hedging_error: np.ndarray,
    transaction_costs: np.ndarray,
    n_rebalances: np.ndarray,
) -> dict[str, float]:
    """Compute summary metrics for a vector of pathwise hedging errors."""

    losses = -hedging_error
    quantiles = np.quantile(hedging_error, [0.01, 0.05, 0.5, 0.95, 0.99])
    return {
        "mean_hedging_error": float(np.mean(hedging_error)),
        "std_hedging_error": float(np.std(hedging_error, ddof=0)),
        "rmse_hedging_error": float(np.sqrt(np.mean(np.square(hedging_error)))),
        "mae_hedging_error": float(np.mean(np.abs(hedging_error))),
        "q01_hedging_error": float(quantiles[0]),
        "q05_hedging_error": float(quantiles[1]),
        "q50_hedging_error": float(quantiles[2]),
        "q95_hedging_error": float(quantiles[3]),
        "q99_hedging_error": float(quantiles[4]),
        "var_95_loss": float(np.quantile(losses, 0.95)),
        "es_95_loss": expected_shortfall(losses, alpha=0.95),
        "mean_transaction_cost": float(np.mean(transaction_costs)),
        "mean_n_rebalances": float(np.mean(n_rebalances)),
    }
