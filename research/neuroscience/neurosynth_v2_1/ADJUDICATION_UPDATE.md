# Neurosynth v2.1 — Adjudication Update (Proposed)

**Date:** 2026-12-23  
**Repository:** `CapAhabb/EmoLabs`  
**Status:** Proposed record-level corrections; independent human review pending  
**Scope:** Six adjudication entries supplied for the v2.1 correction cycle

## Purpose

This addendum preserves six proposed record-level adjudications associated with the v2.1 automated screening pass. It is an append-only research record and does not replace or rewrite the v1 historical baseline, the v2 package, or the prior independent audit.

The complete row-level ledger is stored in [`ADJUDICATION_LEDGER.csv`](ADJUDICATION_LEDGER.csv).

## Proposed dispositions

| ID | Record | Proposed class | Principal issue |
|---|---|---:|---|
| ADJ-001 | `24804780__reward` | C | MNI/Talairach conflict; regression/drinking-characteristic table |
| ADJ-002 | `24821182__pain` | F | MNI/Talairach provenance conflict |
| ADJ-003 | `28991914__pain` | C | Activation and functional-connectivity tables mixed |
| ADJ-004 | `23273106__pain` | C | Uncorrected THC main effect does not establish the required isolated evoked-pain contrast |
| ADJ-005 | `25190643__reward` | B | Reward and social-brain effects combined across diagnostic groups |
| ADJ-006 | `25280778__reward` | B | Reward receipt and social-context manipulation combined; independent coordinate-space conflict also reported |

## Review status and interpretation

All six rows retain `PENDING_INDEPENDENT_HUMAN_REVIEW`. The supplied reviewer field identifies a pipeline-auditor session, not a completed independent human adjudication. These proposed dispositions must not be represented as finally human-verified.

ADJ-006 records two distinct issues: a multi-factor reward/social-context design and a Neurosynth TAL versus paper MNI coordinate-space discrepancy. The multi-condition classification does not erase the separate provenance defect.

The ledger retains the supplied source paths, SHA-256 values, table references, excerpts, reviewer field, and review date. The paths are provenance references from the supplied audit environment; this repository commit does not independently establish that those files are present in this repository or re-hash them.

## Acceptance boundary

This update is not acceptance of the v2.1 pipeline as a whole and is not a final Class A validation. It records proposed corrections for six identified records. The broader v2.1 assessment remains subject to:
- confirming the automated v2.1 output agrees with these proposed dispositions;
- validating source identity and the cited evidence for each row;
- retaining both independent defects where a record has more than one;
- checking the old-versus-new reconciliation and regression results for unintended changes.

No full 3,190-record manual re-review is implied. Mechanical reconciliation should be automated, with human review focused on residual candidate records and unresolved adjudications.

## Governance

No Emo-AI engine or architecture changes are authorized or implied. Gate A remains BLOCKED; Decision 9 remains HOLD; Decisions 1, 2 (Approach A), and 7 remain unchanged.

