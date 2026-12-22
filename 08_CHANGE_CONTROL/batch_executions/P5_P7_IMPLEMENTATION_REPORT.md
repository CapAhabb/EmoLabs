# P5–P7 Implementation and Verification Report

- Branch: `p5-p7-stabilization`
- Parent baseline: P1–P4 stabilized HEAD `19616667350fdbe985f9110278af67b834084bfe`
- Scope: P5, P6, P7 only. P8 was not implemented or modified.

## Implemented

### P5 — Coordinate-local baseline dwell
- Replaced scalar baseline dwell state with a validated six-element vector; scalar construction remains a compatibility convenience that explicitly broadcasts at state creation.
- Baseline derivative and EXACT split-step gates now evaluate permission, dwell maturity, and displacement independently for each coordinate.
- Simulation advances or resets each dwell coordinate independently. A mature coordinate can no longer authorize migration on a newly activated coordinate.

### P6 — State and continuation contracts
- Simulation now rejects escalation-state shape mismatches rather than silently broadcasting or erasing state. Required shapes: A/B1/C `(1,)`, B2 `(3,)`, B3 `(6,)`.
- Added explicit `convert_state_for_arch()` with `zero`, `mean`, `max`, and scalar-only `broadcast` policies. The runner never calls it implicitly.
- Fresh episodes remain the default. Nonzero time/sequence requires `resume=True`; resumed runs preserve the clock, sequence, epoch, and state. Resumed event and custom times are absolute simulation times.
- Non-C architectures reject hybrid mode/dwell state rather than silently resetting mode while leaking dwell timers.
- Updated architecture-comparison/history experiment callers and stateful tests to use explicit architecture-shaped state and continuation semantics.

### P7 — Event and provenance integrity
- Duplicate non-empty event IDs are rejected at run entry; anonymous empty IDs remain permitted.
- Baseline permission is a six-coordinate mask derived from positive effective impulse per coordinate, preventing trusted input on one coordinate from piggybacking on another.
- Zero-duration and out-of-horizon events increment `IntegrationDiagnostics.dropped_events` and add a diagnostic note.
- Additive non-negative event forcing remains uncapped; the existing bounded primary dynamics and state-domain enforcement remain responsible for keeping E in `[0,1]^6`.
- `EvidenceType` and `significance` are explicitly documented as validated metadata reserved for future calibrated policy; no unvalidated weighting rule was invented. The existing model-generated provenance firewall remains unchanged.

## Verification
- Targeted regression set: **66 passed** (P5–P7 regressions, P1–P4 stabilization regressions, stateful sequences, property tests, escalation, and provenance-gated escalation).
- New P5/P6/P7 tests: **13 passed**, including all four integration methods for cross-coordinate dwell isolation.
- `compileall` completed for `src`, `tests`, and `experiments`.
- Full repository suite was not used as the release gate in this run; the targeted regression set is the reported verification scope.

## Deliberate exclusions
- No P8 changes, no new emotional labels, no change to the six-coordinate E/B architecture, and no changes to historical P1–P4 commits or artifacts.