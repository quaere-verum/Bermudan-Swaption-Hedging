# Regression Hardening

The refactor preserves numerical behavior while changing module boundaries. The
regression suite should catch accidental changes to accounting conventions,
report schemas, strategy comparison behavior, and semi-static diagnostics.

## Invariants

- Short-target convention: positive hedging error is seller profit.
- `loss = -hedging_error`.
- Strategies decide positions; accounting computes PnL.
- Shared-path comparisons reuse identical outer artifacts.
- Standard report files keep their required columns.
- Semi-static remains the principal Bermudan baseline in comparisons.

## Tolerance Policy

Use exact equality only for structural checks, schema checks, and deterministic
integer counts. Use numerical tolerances for floating metrics:

```text
absolute tolerance: 1e-8 for deterministic path accounting identities
relative tolerance: 1e-10 for deterministic aggregate metrics
looser tolerances should be documented in the test when stochastic training is involved
```

## Required Regression Areas

- Deterministic no-hedge run preserves pathwise accounting identities.
- Repeated shared-path strategy comparisons are reproducible.
- Standard report frames validate against `rates_hedging.reports.schemas`.
- Workflow helpers preserve canonical strategy ordering.
- Semi-static training/deployment tests preserve ladder behavior and diagnostics.

## Intentional Changes

When a mathematical change is intentional, update the relevant regression test
with a short note explaining the new convention or tolerance. Architecture-only
changes should not alter benchmark metrics.
