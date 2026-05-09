# Reports

The reporting layer is designed around hedge evaluation. The standard outputs
are meant to answer:

- What is the PnL distribution?
- How large is tail loss, especially ES95?
- Which strategy performs better on identical paths?
- Is the residual risk concentrated near exercise dates or boundaries?
- Does the residual look hedgeable by simple dynamic overlays?

## Questions And Outputs

| Question | Primary output | What to check |
| --- | --- | --- |
| How bad is the tail? | `path_results.parquet`, `tail_metrics.csv` | VaR95, ES95, ES99, RMSE, MAE, and full loss distribution. |
| Which hedge policy works on the same paths? | `strategy_comparison.parquet`, `hedge_policy_metrics.csv` | Compare no hedge, dynamic hedges, semi-static ladder, boundary weighting, and residual overlay under one accounting convention. |
| How much does model choice matter? | `model_risk_matrix.csv`, `robustness_metrics.csv` | Compare inner/outer model pairs across seeds. |
| Is residual risk tied to Bermudan exercise? | `exercise_boundary.parquet`, `boundary_risk_summary.csv` | Group loss by exercise time, exercise region, and distance to the exercise boundary. |
| Can simple rate factors explain the PnL? | `pnl_explain_summary.csv` | Split logged interval PnL into level, slope, curvature, and residual components. |
| Is the residual hedgeable out of sample? | `residual_hedgeability.csv` | Check variance reduction, condition number, and effective rank. |
| How was the semi-static hedge built? | `portfolio_ladder.parquet`, `training_diagnostics.parquet` | Review ladder quantities, stage errors, and boundary-weighting diagnostics. |

## Standard Files

Single runs write these core files when the required data exists:

```text
metrics.json
path_results.parquet
exercise_summary.parquet
exercise_boundary.parquet
residual_diagnostics.parquet
strategy_comparison.parquet
risk_explain.parquet
```

Additional files can include:

```text
sparse_trajectory.parquet
position_trajectory.parquet
training_diagnostics.parquet
portfolio_ladder.parquet
scenario_bundle_metadata.parquet
solver_diagnostics.parquet
hedge_universe_metadata.parquet
```

## Metrics

The main convention is:

```text
loss = -hedging_error
```

Under the short-target convention, positive hedging error means the hedge seller
made money. Positive loss is bad.

Key metrics include:

- mean hedging error;
- standard deviation;
- RMSE and MAE;
- 1%, 5%, 50%, 95%, and 99% quantiles;
- VaR95 and ES95 of loss;
- mean transaction costs;
- mean number of rebalances.

## Path Results

`path_results.parquet` is one row per path. It is the first file to inspect when
debugging a run.

Important columns:

- `target_premium`
- `terminal_wealth_before_target_settlement`
- `target_settlement_value`
- `terminal_wealth_after_target_settlement`
- `hedging_error`
- `loss`
- `total_transaction_costs`
- `n_rebalances`

Bermudan runs also include exercise columns such as `exercised`,
`exercise_time_idx`, and `exercise_time`.

## Exercise Boundary

`exercise_boundary.parquet` is one row per path per exercise monitor date. It
contains:

- `exercise_value`
- `continuation_value`
- `boundary_distance = continuation_value - exercise_value`
- `exercise_region_label`
- `exercise_indicator`
- `policy_target_settlement_value`
- `realized_target_settlement_value`

Region labels:

- `exercise`: exercise value above continuation value.
- `continuation`: continuation value above exercise value.
- `near_boundary`: values are numerically close.
- `unknown`: one of the inputs is unavailable.

This is the main file for understanding whether residual risk is concentrated
near the exercise boundary.

## Residual Diagnostics

`residual_diagnostics.parquet` combines terminal residual rows with any
exercise-boundary rows.

For terminal rows:

- `hedge_residual = loss`
- `hedge_residual_abs`
- `tail_loss_es95_member`

For exercise-boundary rows, the frame adds the exercise-region columns so
terminal residuals can be grouped by boundary date and region.

## Strategy Comparison

`strategy_comparison.parquet` is one row per strategy or model case. It is used
for both single-run summaries and multi-case workflow outputs.

In workflow comparisons, the table can also include:

- `inner_model_case`
- `outer_model_case`
- `case`

## Risk Explain

`risk_explain.parquet` is a compact default explain frame. Today it always
contains a terminal residual component. More granular interval PnL explain
tables can be built from logged position trajectories.

## Reading A Run

A practical inspection order:

1. Open `metrics.json` and check ES95 loss, RMSE, and transaction costs.
2. Open `strategy_comparison.parquet` when comparing cases.
3. Inspect `path_results.parquet` for tail paths.
4. For Bermudans, group `residual_diagnostics.parquet` by
   `exercise_region_label` and `diagnostic_time`.
5. Inspect `exercise_boundary.parquet` around dates where residuals spike.
6. Use `solver_diagnostics.parquet` for residual-overlay conditioning issues.
