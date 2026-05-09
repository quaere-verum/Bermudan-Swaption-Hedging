# Experiments

Experiments evaluate hedge strategies on reusable outer market paths. The rule is simple: when strategies are compared, the realized paths and accounting convention must be the same.

## Canonical Commands

Generate outer artifacts:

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

Regenerate README figures and tables:

```powershell
python docs/readme_assets/generate_readme_assets.py --profile quick
```

## Main Configs

- `configs/experiment/paper_bermudan_benchmark.yaml`: single semi-static Bermudan hedge run.
- `configs/experiment/strategy_comparison.yaml`: no hedge, dynamic hedges, semi-static, and residual overlay on shared paths.
- `configs/experiment/inner_outer_misspecification.yaml`: compare inner/outer model pairings.
- `configs/experiment/exercise_focused_workflow.yaml`: summarize residuals by exercise timing and boundary region.
- `configs/experiment/front_office_risk_explain.yaml`: produce trajectory-backed risk explain tables.
- `configs/experiment/semistatic_boundary_weighting_example.yaml`: advanced training-weight example for boundary-focused fits.

## Programmatic Shared-Path Comparison

Use `run_canonical_strategy_comparison` when the question is:

> How do dynamic hedging, semi-static hedging, and residual overlays compare on the same realized paths?

The helper returns individual run results, a comparison metrics table, concatenated path results, and concatenated residual diagnostics.

Use `run_inner_outer_model_comparison` when the question is:

> What happens when hedge construction uses one inner model but realized rates follow another outer model?

The helper accepts named inner models, named outer artifacts, and named comparison cases so model mismatch is explicit in the output.

Use `build_exercise_focused_report` when the question is:

> Where does residual risk concentrate relative to Bermudan exercise dates and exercise boundaries?

It summarizes exercised versus non-exercised paths, boundary regions, date buckets, tail loss, RMSE, and exercise rates where available.

## Reproducibility

- Set seeds in both outer model configs and semi-static training configs.
- Reuse outer artifact directories across strategy cases.
- Keep `accounting.target_position: short` unless deliberately changing the sign convention.
- Use `logging_level: 1` for path summaries and `logging_level: 2` when trajectory-backed explain tables are required.
