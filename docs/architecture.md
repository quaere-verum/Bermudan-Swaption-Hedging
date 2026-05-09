# Architecture

The repository is organized around hedge evaluation, not standalone pricing.
The core workflow is:

1. Generate or load shared outer market artifacts.
2. Build the target, hedge instruments, inner model, and strategy.
3. Train strategy-specific components if required.
4. Run centralized pathwise accounting on the shared outer paths.
5. Persist metrics, path results, residual diagnostics, and exercise reports.

## Responsibility Split

```text
src/rates_hedging/
  core/          Array utilities, curves, artifacts, market-state storage
  products/      Product-facing compatibility imports
  instruments/   Concrete product specifications
  markets/       Lean market views and model-specific adapters
  pricing/       Inner/realized pricing and batch valuation
  hedges/        Strategy interfaces, registry, baselines, semi-static, overlays
  simulation/    Experiment assembly, exercise handling, accounting loop, comparison
  reports/       Metrics, residual diagnostics, exercise-boundary reports, schemas
  analytics/     Shared persistence and plotting helpers used by reports
```

## Outer Versus Inner Models

Outer models generate realized market paths under the physical measure and save
reusable artifacts:

```text
times.npy
curve_node_times.npy
zero_rate_paths.npy
cash_numeraire.npy
metadata.json
```

Optional model-specific arrays, such as Hull-White factors or SMBM coterminal
rates, are stored alongside those core arrays.

Outer configs accept calibration market data either as top-level
`curve_node_times`/`initial_zero_rates` plus `swaption_cube`, or under
`market_data.curve` and `market_data.swaption_surface`. HW uses the input curve
and can fit its scalar volatility from the supplied normal-vol surface. SMBM
uses the input curve to initialize coterminal swaps and can derive coterminal
initial variances from the supplied normal-vol surface.

Inner models are used by strategies for valuation, sensitivities, training, and
exercise decisions. They consume batched market states. They do not own the
outer paths.

This separation makes comparisons fair: no hedge, dynamic hedge, semi-static
hedge, and overlays can be evaluated on the exact same realized scenarios.

## Pricing Layer

`rates_hedging.pricing` contains the explicit pricing boundary:

- `interfaces.py`: model protocols.
- `inner/factory.py`: inner model construction.
- `realized.py`: realized pricing model construction.
- `batch.py`: hedge value and coupon matrices.
- `lifecycle.py`: maturity/expiry lifecycle helpers.

The simulation loop delegates valuation to this layer instead of embedding
pricing decisions in orchestration code.

## Strategy Layer

`rates_hedging.hedges.registry` is the strategy construction surface. It
provides a canonical strategy catalog and capability metadata. Registered
strategies include:

- `no_hedge`
- `static_hedge`
- `parallel_delta_hedge`
- `dynamic_delta_vega_hedge`
- `paper_semi_static_bond_option`
- `paper_semi_static_residual_delta`

All strategies use the same batched initialize/rebalance interface and leave PnL
accounting to the accounting engine.

## Semi-Static Package

The semi-static logic is split under `rates_hedging.hedges.semi_static`:

- `universe.py`: hedge instrument universe construction.
- `training.py`: trained result object and training report frames.
- `ladder.py`: portfolio ladder representation.
- `deployment.py`: ladder position deployment.
- `diagnostics.py`: boundary weighting and fit diagnostics.
- `paper.py`: paper-style semi-static training algorithm and deployable strategy.

## Simulation Layer

`rates_hedging.simulation` owns the experiment workflow:

- `experiment.py`: config-to-object assembly and outer artifact preparation.
- `exercise.py`: rebalance/retrain masks and Bermudan exercise event resolution.
- `accounting.py`: reporting snapshots around vectorized accounting.
- `runner.py`: the main pathwise accounting loop.
- `comparison.py`: shared-path strategy and inner/outer model comparisons.

## Reporting Layer

Standard reports live under `rates_hedging.reports`:

- `metrics.py`: aggregate hedge metrics.
- `residual_diagnostics.py`: terminal and exercise-boundary residual frames.
- `exercise_boundary.py`: exercise/continuation/boundary diagnostics.
- `strategy_comparison.py`: one-row-per-case comparison tables.
- `schemas.py`: standard output filenames.

Reports are designed for fast review: aggregate metrics, path-level outcomes,
exercise-boundary rows, residual diagnostics, and stable output schemas.
