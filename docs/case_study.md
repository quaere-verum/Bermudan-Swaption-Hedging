# Bermudan Hedge Model-Risk Case Study

This case study describes the default Bermudan hedge comparison used by the README evidence package.

## Setup

The target trade is a receiver Bermudan swaption. The hedge policies include dynamic rate hedges, a dynamic delta-vega hedge, a semi-static bond-option ladder, a boundary-weighted semi-static variant, and a residual-delta overlay.

Outer models generate realized physical paths. Inner models are used for pricing, hedge ratios, training, and exercise decisions. The separation makes it possible to test how hedge performance changes when realized dynamics differ from the model used to build the hedge.

## Accounting

All policies are evaluated with the same short-target convention:

```text
loss = -hedging_error
```

Strategies choose target positions. The accounting engine handles trades, cash accrual, coupon cashflows, transaction costs, exercise settlement, and terminal hedge error.

## Evidence Package

Run:

```powershell
python docs/readme_assets/generate_readme_assets.py --profile quick
```

The generator writes compact outputs under `docs/readme_assets/`:

- `case_study_summary.md`: headline numbers.
- `hedge_policy_metrics.md`: ES95, ES99, RMSE, MAE, exercise rate, rebalances, and costs by hedge policy.
- `model_risk_matrix.md`: inner/outer model comparison across seeds.
- `pnl_explain_summary.md`: level/slope/curvature explain of logged interval PnL.
- `boundary_risk_summary.md`: residual risk grouped by exercise time, exercise region, and boundary-distance bucket.
- `residual_hedgeability.md`: out-of-sample rate-factor hedgeability diagnostics.

## Interpretation

The semi-static hedge is the main benchmark because it addresses Bermudan optionality directly. Dynamic hedges remain useful as comparison cases and as probes of residual risk after the semi-static ladder has been applied.

The residual overlay is reported even when it worsens tail loss. In that case it is treated as a diagnostic result rather than as an improved hedge.

## Limitations And Extensions

The inputs are configured curves and volatility assumptions. The project is set up for controlled hedge comparisons, not market data ingestion.

Natural extensions are:

- collateral and funding cash-account variants;
- a simple margin proxy;
- bid/ask transaction-cost surfaces;
- multi-curve curve construction;
- broader model families and richer calibration diagnostics.
