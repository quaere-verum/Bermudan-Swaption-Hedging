# Swaption Hedging

Rates hedging analytics for Bermudan swaptions under model misspecification.

This is not just a pricing library. It builds callable rates trades, simulates realized market paths, applies pricing and hedging under configurable inner models, runs the hedge book through a single accounting engine, and reports where residual PnL remains.

The central question is:

> If a Bermudan swaption hedge is built under one model, but rates evolve under another, where does the hedge break down?

Bermudans are hard to hedge because the exercise decision is part of the risk. A small move near an exercise date can flip the position between continuation and exercise. That makes average pricing error a weak diagnostic. What matters more is pathwise evidence: loss distributions, shared-path strategy comparisons, model-pair comparisons, exercise-boundary diagnostics, and PnL explain.

## Quickstart

```powershell
python -m pip install -e .
python -m pytest
python docs/readme_assets/generate_readme_assets.py --profile quick
python experiments/run_experiment.py experiment=paper_bermudan_benchmark
```

Main run outputs are written under `outputs/`. For a single experiment, start with:

- `metrics.json`
- `path_results.parquet`
- `strategy_comparison.parquet`
- `residual_diagnostics.parquet`
- `exercise_boundary.parquet`
- `portfolio_ladder.parquet`
- `training_diagnostics.parquet`

For a guided map, see [docs/usage.md](docs/usage.md).

## Scope

- Interest-rate derivatives: swaps, European swaptions, bond options, and Bermudan swaptions.
- Pricing plus hedging: valuation, hedge construction, rebalancing, coupons, settlement, and terminal hedge error.
- Model-risk separation: physical outer paths are distinct from the inner model used for prices, hedge ratios, training, and exercise decisions.
- Shared-path comparison: hedge policies are compared on identical realized paths with identical accounting.
- Portfolio-level analysis: positions, cash, transaction costs, exercise events, and residual PnL are tracked path by path.
- Bermudan diagnostics: residual losses are linked to exercise dates, exercise regions, and distance to the exercise boundary.

## Case Study Results

The README assets are generated from fresh current-code runs with compact configured curves and volatility assumptions. They are controlled experiments for hedge evaluation, not market-data calibration results.

Current case-study tables are in [docs/readme_assets/case_study_summary.md](docs/readme_assets/case_study_summary.md) and [docs/readme_assets/hedge_policy_metrics.md](docs/readme_assets/hedge_policy_metrics.md). The key pattern is:

- Semi-static ES95 reduction versus dynamic delta: **87.99%** on identical SMBM outer paths.
- Misspecification penalty: **12.28 USD mm** median ES95 increase for HW-inner / SMBM-outer versus matched HW-inner / HW-outer.
- Residual overlay result: **+127.81 USD mm** ES95 versus the semi-static hedge, so the overlay is shown as a failed tail improvement in this run.
- Boundary diagnostic: tail losses are more concentrated in paths that spend time close to the exercise boundary.

The no-hedge row is kept as a premium-and-settlement control, not as the hedge benchmark. The comparison that matters for this case study is what remains after replacing a purely dynamic hedge with a semi-static Bermudan hedge, and whether any residual overlay survives out-of-sample checks.

## Results Snapshot

![Terminal loss distribution](docs/readme_assets/figures/loss_distribution.png)

The loss distribution is the first chart to read. The right tail shows whether a hedge protects the short Bermudan book under realized paths, not just whether it has a reasonable average error.

![Strategy tail comparison](docs/readme_assets/figures/strategy_tail_comparison.png)

Tail metrics are shown next to RMSE and MAE. Dynamic hedges are useful comparison points, but the semi-static ladder is the main benchmark because it targets callable optionality directly.

![Tail frontier](docs/readme_assets/figures/tail_frontier.png)

The frontier puts hedge quality next to trading intensity. This helps separate genuine tail reduction from policies that simply rebalance more often.

![Model-risk heatmap](docs/readme_assets/figures/model_risk_heatmap.png)

The model-risk matrix compares inner/outer combinations across seeds. It shows what happens when the pricing model differs from the realized dynamics.

![Exercise-boundary scatter](docs/readme_assets/figures/exercise_boundary_scatter.png)

The boundary scatter links terminal loss to the minimum observed value of `|continuation - exercise|`. Large losses are investigated against the exercise geometry rather than treated as unexplained noise.

![PnL explain summary](docs/readme_assets/figures/pnl_explain_summary.png)

The PnL explain uses logged pathwise wealth and realized curve moves to split interval PnL into level, slope, curvature, and residual components. It is a compact check on what simple rate factors can and cannot explain.

Supporting tables:

- [case_study_summary.md](docs/readme_assets/case_study_summary.md)
- [hedge_policy_metrics.md](docs/readme_assets/hedge_policy_metrics.md)
- [model_risk_matrix.md](docs/readme_assets/model_risk_matrix.md)
- [pnl_explain_summary.md](docs/readme_assets/pnl_explain_summary.md)
- [boundary_risk_summary.md](docs/readme_assets/boundary_risk_summary.md)
- [residual_hedgeability.md](docs/readme_assets/residual_hedgeability.md)
- [tail_metrics.md](docs/readme_assets/tail_metrics.md)
- [calibration_diagnostics.md](docs/readme_assets/calibration_diagnostics.md)

Regenerate the figures and tables:

```powershell
python docs/readme_assets/generate_readme_assets.py
```

The default `publication` profile uses a larger path count and seed sweep. Use `--profile quick` for local checks. Raw run directories are removed after compact assets are written unless `--keep-runs` is supplied.

## Architecture

The package is organized around hedge evaluation:

- `rates_hedging.instruments`: product specifications.
- `rates_hedging.models.outer`: physical market path generation.
- `rates_hedging.models.inner` and `rates_hedging.pricing`: valuation, trees, analytics, and bump-and-revalue sensitivities.
- `rates_hedging.hedges`: dynamic hedges, semi-static ladders, boundary-weighted variants, and residual overlays.
- `rates_hedging.simulation`: experiment assembly, exercise handling, shared-path comparisons, and accounting.
- `rates_hedging.reports`: metrics, residual diagnostics, exercise-boundary reports, plots, and schemas.

The outer model generates reusable market artifacts. The inner model is what the strategy uses for prices, hedge ratios, training, and exercise decisions. Keeping those layers separate is what makes misspecification experiments clean.

## Canonical Workflows

Generate reusable outer artifacts:

```powershell
python experiments/generate_outer_artifacts.py outer_model=hull_white_1f outer_artifacts.mode=regenerate
```

Run the main Bermudan semi-static benchmark:

```powershell
python experiments/run_experiment.py experiment=paper_bermudan_benchmark
```

Run a risk-explain version with trajectory logging:

```powershell
python experiments/front_office_risk_explain.py experiment=front_office_risk_explain
```

Regenerate README evidence:

```powershell
python docs/readme_assets/generate_readme_assets.py --profile quick
```

The canonical comparison helpers live in `rates_hedging.simulation.comparison`:

- `run_canonical_strategy_comparison`
- `run_inner_outer_model_comparison`
- `build_exercise_focused_report`

## Accounting Convention

The repo uses a short-target convention:

```text
loss = -hedging_error
```

Positive hedging error means the hedge seller made money. Positive loss is bad. Strategies choose positions; the accounting engine handles trades, transaction costs, cash accrual, coupon cashflows, target settlement, and terminal hedge error.

## Interpretation

- The project evaluates hedge quality, not just model prices.
- Strategy comparisons are fair because they reuse outer paths and one accounting engine.
- Semi-static Bermudan hedging is treated as the central benchmark, while dynamic hedges and overlays are used to test residual risk.
- Negative results are kept when they matter, especially unstable residual overlays.
- The reporting layer links aggregate tails back to pathwise exercise behavior, model choice, training diagnostics, and rate-factor PnL explain.

## Limitations

- Inputs are compact configured curves and volatility assumptions, not live market data.
- The SMBM and Hull-White examples are designed for controlled model-comparison experiments, not full curve construction.
- Initial margin, funding valuation, collateral optionality, and multi-curve conventions are outside the current scope.
- The PnL explain is a compact rate-factor diagnostic, not a full PnL explain stack.

## Development

```powershell
python -m pytest
```

The tests cover pricing identities, vectorized accounting, outer artifact reproducibility, physical-measure calibration metadata, semi-static training and deployment, residual overlays, report schemas, README asset generation, and canonical workflow behavior.

More detail:

- [docs/usage.md](docs/usage.md)
- [docs/case_study.md](docs/case_study.md)
- [docs/architecture.md](docs/architecture.md)
- [docs/experiments.md](docs/experiments.md)
- [docs/reports.md](docs/reports.md)
- [docs/strategies.md](docs/strategies.md)
- [docs/semi_static.md](docs/semi_static.md)
