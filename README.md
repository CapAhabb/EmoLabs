# EmoLab — Emo-AI Research & Validation Laboratory

**Repository identity:** EmoLab  
**Handoff baseline:** EMO_AI_REPOSITORY_002  
**Prepared:** December 21, 2026

EmoLab preserves the verified REPOSITORY-002 handoff and adds foundational governance, reproducibility records, stabilization findings, and narrowly scoped corrections to the active implementation. It contains the Directive 001–007 material available at ingestion, seven separate Directive 007 reports, nine unpacked Directive 003 focus Python files, exact historical patch diffs, the frozen D005.1 baseline, canonical v0.1 materials, theoretical notes, and the verbatim source archive.

> **Start with code lineage:** open `06_IMPLEMENTATION/CODE_LINEAGE_AND_DIFFS.md` and `06_IMPLEMENTATION/code_diffs/`.

## Directory Overview

- **`00_GOVERNANCE/project_instructions/`** — Read `000_CONTEXT_DIRECTIVE.md` and then `001_PROJECT_DIRECTIVE.md`. Other previously missing governance materials remain explicitly absent.
- **`01_DIRECTIVES/`** — Available directive reports and records; original owner prompts for several directives remain absent.
- **`02_AUDITS/`** — Stage 1 Spec Audit and audits for Directives 003–007.
- **`03_ARCHITECTURE/`** — Canonical v0.1 PDF and mathematical specification, separated from the conflicting 12-channel theoretical notes.
- **`04_RESEARCH/`** — Protocols, experiment reports, analyses, read-only result snapshots, and non-canonical psychological correspondence notes.
- **`05_WORKERS/gemini/`** — Gemini worker instructions, work records, findings, deliverables, and handoffs.
- **`06_IMPLEMENTATION/`**
  - `CODE_LINEAGE_AND_DIFFS.md` — Plain-English guide to snapshots and code changes.
  - `code_diffs/` — Exact historical unified patches.
  - `emo_ai_lab_live/` — Active implementation after authorized P1–P4 stabilization, final commit `16870dd586028c79787323ff00a0fd8dc32f8fd9` (`engine_sha256 = 0761d5ea7cdfa73a`).
  - `snapshots/` — Preserved D002, D003, and frozen D005.1 implementation snapshots.
- **`07_TESTING/`** — Fourteen test files, the original D006.1 execution record, and EmoLab verification runs.
- **`08_CHANGE_CONTROL/`** — Original correction plans and baseline records, STAB-001 through STAB-006, and per-stage rollback bundles for P1–P4.
- **`09_SOURCE_ARCHIVE/`** — Byte-for-byte originals for all 115 accessible source files, preserving original paths and filenames.

## Current Stabilization State

The active implementation has completed the authorized P1–P4 sequence:

1. **P1 — EXACT solver:** P and B now use closed-form exponential updates under frozen step coefficients. This is not claimed to be the exact solution of the fully coupled system when coefficients vary continuously.
2. **P2 — Baseline boundaries:** Adaptive baselines are hard-clamped to their configured interval with diagnostics. Escalation architectures default to `CLAMPED_BASELINE`; `STRICT_EXACT` remains an explicit diagnostic option.
3. **P3 — Escalation modulation:** `BOUNDED_HILL` is the stabilized default, with a theoretical relative modulation-gain ceiling of 3.2x. `ORIGINAL` remains explicit for historical reproduction and ablation.
4. **P4 — Escalation provenance:** Only active corroborated events can drive escalation under standard provenance policies. Primary and escalation impulse channels are separated; residual displacement alone cannot replenish P after the active event ends.

P1–P4 previously passed 104 tests. The P5–P7 targeted regression gate passed 66 tests under Python 3.14.10; see `08_CHANGE_CONTROL/batch_executions/P5_P7_IMPLEMENTATION_REPORT.md`. Per-stage reports are `STAB_003` through `STAB_006` in `08_CHANGE_CONTROL/stabilization/`.

## Remaining Scope / Not Included

- P5–P7 were implemented and regression-tested on branch `p5-p7-stabilization`; P8 remains separate research and has not been implemented.
- Coordinate-local baseline dwell is implemented in P5.
- `EvidenceType` and `significance` policy semantics remain a separate unresolved item.
- No observer/perception/reasoning/memory/decision layer, RASS, or 12-dimensional expansion was added.
- The P5–P7 implementation snapshot is published on the `p5-p7-stabilization` branch.

## Administrative Files

- `PROJECT_MANIFEST.md` — Original source mappings plus generated administrative documents and current live-engine hashes.
- `SOURCE_REGISTER.md` — Original source hashes, duplicate groups, missing materials, and filename cross-reference.
- `CHANGELOG.md` — Repository reconstruction and stabilization history.
- `EMOLAB_REPOSITORY_001_REPORT.md` — Initial handoff preparation report; preserved unchanged.
- `EMOLAB_REPOSITORY_002_REPORT.md` — P1–P4 stabilization handoff and packaging report.

## Preservation Boundary

The original `EMO_AI_REPOSITORY_002.zip`, its extracted handoff folder, `09_SOURCE_ARCHIVE/`, and frozen implementation snapshots remain unchanged. Post-handoff code corrections are isolated to `06_IMPLEMENTATION/emo_ai_lab_live/`, documented in change control, and tracked in Git. The locked v0.1 architecture remains three paired axes and six independent unipolar coordinates with six adaptive baselines; no 12-dimensional expansion, RASS, or observer implementation has been introduced.