# README Asset Notes

Generated with `quick` profile by `docs/readme_assets/generate_readme_assets.py`.
The evidence package uses fresh current-code runs under physical outer dynamics and configured compact curve/volatility inputs. It is meant to check hedge behavior, not to claim live-market calibration.

On the primary seed, dynamic delta ES95 loss is 166.29 USD mm versus 19.98 USD mm for the semi-static hedge. The residual-delta overlay worsens ES95 to 147.78 USD mm in this setup, which is an observed instability rather than a successful improvement.

Across the seed sweep, the median ES95 loss for HW-inner / SMBM-outer semi-static hedging is 19.98 USD mm, compared with 7.70 USD mm for the matched HW-inner / HW-outer case. That is the misspecification comparison used in the README.

The boundary scatter is path-level: one row per path with the minimum observed exercise-boundary distance and terminal loss. The ES95 tail membership rate is 5.1% by construction at the path level, while the figure shows whether those tail paths live near the exercise boundary.

The case-study package also writes `case_study_summary`, `hedge_policy_metrics`, `model_risk_matrix`, `pnl_explain_summary`, `boundary_risk_summary`, and `residual_hedgeability` tables.
