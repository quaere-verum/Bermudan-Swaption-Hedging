# Strategies

Strategies decide positions. They do not compute PnL. The simulation accounting
engine handles trades, transaction costs, coupon cashflows, cash accrual, target
settlement, and terminal hedging error.

## Interface

Every strategy supports batched initialization and rebalancing:

```python
initialize_batch(target, hedge_instruments, state, inner_model) -> positions
rebalance_batch(time_idx, target, hedge_instruments, state, inner_model, current_positions) -> positions
```

Position arrays have shape:

```text
(n_paths, n_hedge_instruments)
```

## Registry

Strategies are built through `rates_hedging.hedges.registry`.

Registered strategies:

- `no_hedge`
- `static_hedge`
- `parallel_delta_hedge`
- `dynamic_delta_vega_hedge`
- `paper_semi_static_bond_option`
- `paper_semi_static_residual_delta`

The registry exposes capability metadata, including whether a strategy requires
training, generates hedge instruments, uses dynamic rebalancing, or uses a
residual overlay.

## No Hedge

`no_hedge` is the accounting baseline. It receives the target premium and pays
target settlement under the short-target convention.

Use it to understand the raw liability distribution.

## Static Hedge

`static_hedge` sets positions at initialization and then holds them. It supports
fixed weights, price-ratio weights, or a one-off delta fit.

Use it as a basic sanity baseline.

## Dynamic Delta

`parallel_delta_hedge` uses bump-and-revalue to match the target parallel rate
delta with configured hedge instruments.

It is useful, but it is not the main Bermudan benchmark.

## Dynamic Delta-Vega

`dynamic_delta_vega_hedge` matches rate and swaption-vol scenario PnL exposures
using the existing scenario bundle infrastructure.

Use it to test whether adding volatility exposure helps relative to pure
parallel delta.

## Semi-Static

`paper_semi_static_bond_option` trains a semi-static Bermudan hedge ladder and
deploys the generated hedge book through time.

This is the principal baseline for Bermudan hedge evaluation.

## Semi-Static Plus Residual Overlay

`paper_semi_static_residual_delta` starts from the semi-static ladder and solves
a dynamic rate-residual overlay. The overlay is intended to attack the remaining
structured residual risk, not to replace the semi-static hedge.

Inspect `solver_diagnostics.parquet` when this strategy behaves unexpectedly.

## Recommended Comparison Order

Use this order for standard comparisons:

1. `no_hedge`
2. `parallel_delta_hedge`
3. `dynamic_delta_vega_hedge`
4. `paper_semi_static_bond_option`
5. `paper_semi_static_residual_delta`

That order shows how much risk is removed by dynamic hedging, how much more is
removed by semi-static replication, and what residual overlays can or cannot
clean up.
