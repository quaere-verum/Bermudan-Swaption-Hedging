# Semi-Static Bermudan Baseline

Semi-static hedging is the center of the Bermudan story in this repository.

Dynamic hedges react through time. Semi-static hedges try to replicate a large
part of the Bermudan optionality with a portfolio ladder that is trained once
and deployed across exercise dates. For Bermudans, this is often a much stronger
baseline than pure dynamic delta hedging.

## Concept

The semi-static strategy builds a hedge ladder by working backward through the
exercise dates. At each stage it fits the continuation or exercise-related
target with a portfolio of hedge instruments. The trained ladder is then
converted into generated hedge instruments and positions that the accounting
engine can hold and rebalance.

The key question after training is not simply whether the average error is low.
It is:

> Where does the residual risk remain?

The expected answer is near exercise dates and exercise boundaries, especially
where continuation and exercise values are close.

## Package Layout

```text
rates_hedging.hedges.semi_static/
  universe.py      Candidate hedge instrument universes
  training.py      Trained result and training report frames
  ladder.py        Portfolio ladder representation
  deployment.py    Position deployment through time
  diagnostics.py   Boundary weights and fit summaries
```

## Universes

The semi-static universe layer supports cash, bonds, bond options, swaptions,
and synthetic swaption combinations depending on config. Richer universes can
improve fit quality, but they also increase training cost and conditioning
risk.

Useful outputs:

- `hedge_universe_metadata.parquet`
- `portfolio_ladder.parquet`
- semi-static instrument summaries under `analysis/semistatic_instruments`

## Boundary Weighting

Boundary weighting increases training weight near the exercise boundary:

```text
w = 1 + lambda * exp(-abs(continuation - exercise) / eta)
```

Use it when a hedge has acceptable global fit but poor behavior near exercise
decision regions. Inspect the boundary-weighting summary to confirm that the
effective sample size is still reasonable.

Useful outputs:

- `training_diagnostics.parquet`
- `analysis/semistatic_training/boundary_weighting_summary.csv`
- `residual_diagnostics.parquet`
- `exercise_boundary.parquet`

## Deployment

During simulation, the trained ladder generates hedge positions. The strategy
decides desired positions; centralized accounting handles trades, costs,
cashflows, target settlement, and terminal hedging error.

This keeps the semi-static hedge comparable with dynamic baselines under exactly
the same accounting conventions.

## Residual Overlay

The residual overlay strategy adds a dynamic rate hedge on top of the
semi-static ladder. It solves against remaining scenario PnL exposures after the
semi-static book is applied.

Use it to diagnose whether remaining risk is linearly hedgeable by the chosen
overlay instruments. If overlay conditioning is poor, inspect
`solver_diagnostics.parquet`.

## What To Inspect

For a semi-static Bermudan run:

1. `metrics.json`: ES95 loss and RMSE.
2. `portfolio_ladder.parquet`: ladder composition.
3. `training_diagnostics.parquet`: fit quality by exercise date.
4. `exercise_boundary.parquet`: continuation, exercise, and boundary distance.
5. `residual_diagnostics.parquet`: residual concentration by date and region.
6. `solver_diagnostics.parquet`: residual-overlay conditioning, if used.

The ideal semi-static hedge does not merely reduce mean error. It leaves a
residual that is small, explainable, and concentrated in economically sensible
places.
