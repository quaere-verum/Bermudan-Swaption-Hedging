# Usage Guide

This page gives a short path through the repository and the main experiment outputs.

## Quick Check

1. Read the README overview and results section.
2. Open `docs/readme_assets/case_study_summary.md` for the compact metrics table.
3. Open `docs/readme_assets/hedge_policy_metrics.md` for the hedge-policy comparison.
4. Run `python -m pytest`.
5. Run `python docs/readme_assets/generate_readme_assets.py --profile quick` to regenerate the figures from current code.

## Detailed Check

1. Run `python experiments/run_experiment.py experiment=paper_bermudan_benchmark`.
2. Inspect `outputs/` for `metrics.json`, `path_results.parquet`, `strategy_comparison.parquet`, `exercise_boundary.parquet`, and `residual_diagnostics.parquet`.
3. Compare `docs/readme_assets/model_risk_matrix.md` with `docs/readme_assets/robustness_metrics.md`.
4. Inspect `docs/readme_assets/pnl_explain_summary.md` and `docs/readme_assets/residual_hedgeability.md` for rate-factor explain diagnostics.

## Main Ideas

- Bermudan swaptions are difficult to hedge because exercise decisions create boundary risk.
- Semi-static hedging is the central Bermudan benchmark because it targets callable optionality directly.
- Dynamic hedges are useful comparison cases and residual-risk diagnostics.
- Outer models generate realized physical paths; inner models drive pricing, training, hedge ratios, and exercise decisions.
- All strategies run through the same pathwise accounting engine.

## Implementation Ideas

- Product specs are lightweight; pathwise state lives in arrays.
- Outer market artifacts are reusable so strategy comparisons use the same paths.
- Reports use standard tables: metrics, path results, residual diagnostics, exercise boundaries, ladder/training tables, and compact README assets.
- Tests cover pricing identities, accounting signs, model artifacts, semi-static training, residual overlays, workflow composition, and README evidence generation.

## Commands

```powershell
python -m pytest
python experiments/run_experiment.py experiment=paper_bermudan_benchmark
python experiments/front_office_risk_explain.py experiment=front_office_risk_explain
python docs/readme_assets/generate_readme_assets.py --profile quick
```

## Reading A Run

Start with `metrics.json` for aggregate tail risk. Then inspect `path_results.parquet` for terminal path outcomes, `exercise_boundary.parquet` for continuation versus exercise values, and `residual_diagnostics.parquet` for how tail losses line up with exercise regions. For semi-static runs, `portfolio_ladder.parquet` and `training_diagnostics.parquet` explain how the hedge was constructed.
