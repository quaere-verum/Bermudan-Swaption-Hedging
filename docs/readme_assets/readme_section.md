## Bermudan Hedging Results Snapshot

These figures are generated from fresh current-code runs under physical outer dynamics and configured compact inputs.

Headline case-study numbers:

- Semi-static ES95 reduction versus dynamic delta: 87.99%.
- HW-inner / SMBM-outer misspecification penalty: 12.28 USD mm median ES95.
- Residual-delta overlay ES95: 147.78 USD mm versus 19.98 USD mm for the semi-static hedge.

![Terminal loss distribution](docs/readme_assets/figures/loss_distribution.png)

The full loss distribution is the main evidence. On identical SMBM paths, dynamic delta has ES95 loss of 166.29 USD mm versus 19.98 USD mm for semi-static. The residual-delta overlay worsens ES95 to 147.78 USD mm here, so it is treated as an observed instability rather than a successful enhancement.

![Strategy tail comparison](docs/readme_assets/figures/strategy_tail_comparison.png)

Tail metrics and RMSE/MAE are reported together so the semi-static baseline is not judged by one average number.

![Tail frontier](docs/readme_assets/figures/tail_frontier.png)

The frontier compares tail loss with mean rebalances, so higher trading intensity is visible rather than hidden.

![Misspecification robustness](docs/readme_assets/figures/misspecification_seed_robustness.png)

The misspecification result is shown across seeds: matched HW paths and SMBM realized paths produce different semi-static tail loss profiles.

![Exercise-boundary scatter](docs/readme_assets/figures/exercise_boundary_scatter.png)

Residual risk is inspected path-by-path using terminal loss and minimum distance to the exercise boundary.

![Semi-static ladder and training](docs/readme_assets/figures/semistatic_ladder_training.png)

The semi-static hedge is exposed as a ladder with stage-level training diagnostics rather than a black-box strategy.

Detailed tables are in `docs/readme_assets/case_study_summary.md`, `docs/readme_assets/hedge_policy_metrics.md`, `docs/readme_assets/model_risk_matrix.md`, and `docs/readme_assets/source_data/`.
