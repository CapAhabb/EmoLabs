# Foundation Milestone 001 — Neurosynth Single-Condition Evidence Audit

**Project:** Emotional Affective Systems Research  
**Record ID:** FND-001  
**Status:** FROZEN — reported-results snapshot; independent artifact audit pending  
**Freeze date:** 2026-12-23  
**Research phase:** Biological evidence foundation  
**Source:** Neurosynth v7-derived condition/region analysis  
**Upstream source commit reported:** `ebf6d73172d664bcfbf419c9ae6aaede8d9a1cfe`

---

## 1. Purpose and decision

This milestone records the completion of a single-condition evidence-separation exercise on the existing Neurosynth v7-derived dataset.

The exercise was undertaken because the earlier exploratory analysis assigned condition labels using abstract keyword/TF-IDF matches. A study could consequently be assigned to multiple conditions even when its experiment or contrast did not isolate those conditions. Reproducible output from such labels would not, by itself, establish that the intended biological condition had actually been measured.

The new exercise classifies each input study-condition pair into an auditable disposition and restricts the primary evidence set to records designated as individually verified single-condition evidence.

**Decision:** Preserve and freeze the reported audit outcome as Foundation Milestone 001. Do not use the earlier keyword-derived maps, cross-condition similarities, or two-component dimensionality result as evidence for discrete-emotion neural distinctiveness or biological dimensionality.

This is a research-data quality milestone. It is not a validation or falsification of the Emo-AI computational architecture.

## 2. Scope and reconciliation

The reported input population reconciles as follows:

| Measure | Reported result |
|---|---:|
| Input study-condition pairs | 3,190 |
| Unique PMIDs | 2,412 |
| Duplicate input pairs | 0 |
| Neurosynth v7 condition counts reproduced | 9 of 9 |
| PubMed XML abstracts/metadata retrieved | 2,412 / 2,412 |
| Europe PMC open-access studies | 509 |
| OA single-condition candidates whose full-text XML table captions were retrieved and audited | 184 / 184 |
| Initially promoted A records manually inspected | 55 |
| Documented overrides applied during manual inspection | 6 |
| Reported SHA-256 checks | 20 / 20 |

The upstream Neurosynth condition counts were reportedly reproduced against commit `ebf6d73172d664bcfbf419c9ae6aaede8d9a1cfe`.

The reported audit used PubMed XML abstracts and metadata for all 2,412 PMIDs, checked Europe PMC open-access status, and retrieved/audited full-text XML `<table-wrap>` captions for all 184 open-access single-condition candidates.

**Evidence boundary:** The figures in this document are transcribed from the completed-work report supplied on 2026-12-23. The generated package, scripts, logs, source extracts, and SHA-256 manifest have not yet been independently inspected in this repository session. Therefore, the reported counts and hash verification are recorded as agent-reported results, not as an independent reproduction by this repository commit.

## 3. Classification results

Every one of the 3,190 input study-condition pairs was reportedly assigned one disposition.

| Class | Classification | Count | Share |
|---|---|---:|---:|
| A | VERIFIED_SINGLE_CONDITION | 49 | 1.54% |
| B | MULTI_CONDITION | 1,369 | 42.9% |
| C | AMBIGUOUS | 564 | 17.7% |
| D | KEYWORD_ONLY | 351 | 11.0% |
| E | NON_TARGET_OR_CONTROL | 59 | 1.8% |
| F | UNVERIFIABLE | 798 | 25.0% |
| **Total** | | **3,190** | **100% (rounded)** |

### 3.1 Verified single-condition records (Class A)

The reported 49 A records have the following distribution:

| Condition | Verified records | MNI records |
|---|---:|---:|
| Reward | 21 | 17 |
| Pain | 21 | 15 |
| Threat | 2 | 2 |
| Fear | 1 | 1 |
| Anger | 2 | 1 |
| Sad | 1 | 0 |
| Happy | 1 | 0 |
| Anxiety | 0 | 0 |
| Disgust | 0 | 0 |
| **Total** | **49** | **36** |

Coordinate-space distribution of Class A:

- MNI: 36
- Talairach (TAL): 6
- UNKNOWN: 7

The pain records reportedly include distinct direct-nociceptive-stimulation and observed/empathic-pain subconditions. These must not be pooled automatically. Reward also requires assessment for meaningful task/paradigm heterogeneity before aggregation.

The absence of MNI coordinates for some verified records does not invalidate their condition classification; it does mean those records cannot be included in an MNI-space regional analysis without a documented, appropriate transformation or other justified handling.

### 3.2 Quarantined records

- **B — MULTI_CONDITION (1,369):** The experiment/contrast involves competing conditions that cannot be separated into one verified target using the available evidence. The report notes that 207 of 225 happy assignments (92.0%) fell into this class.
- **C — AMBIGUOUS (564):** Available evidence does not establish one sufficiently specific experimental target.
- **D — KEYWORD_ONLY (351):** The condition assignment is supported only by keyword/TF-IDF matching rather than adequate experimental evidence. Anxiety contributes 142 such records.
- **E — NON_TARGET_OR_CONTROL (59):** The term is incidental, negated, used as a control/comparator, or otherwise not the experimental target. The report identifies reviews/meta-analyses, withdrawn/retracted papers, non-human studies, semantic collisions, and structural morphometry among these cases.
- **F — UNVERIFIABLE (798):** Required source evidence could not be obtained or checked. This includes 787 abstract-level single-condition candidates quarantined because full text was unavailable. The report states that 1,903 of 2,412 unique studies lacked Europe PMC open-access XML.

Quarantine is not a claim that the underlying study is scientifically invalid. It means the study does not meet this audit's current evidence standard for inclusion in the primary single-condition dataset.

## 4. Scientific interpretation and limits

### 4.1 What this audit supports

1. The original keyword-derived condition assignments were not a sufficiently reliable basis for treating all 3,190 study-condition pairs as isolated experimental conditions.
2. The current verification process produced a much smaller candidate evidence pool: 49 reported Class A records.
3. On the reported evidence, only reward and pain have pools of more than two verified records. Both require additional subdivision and heterogeneity review.
4. The available verified pool is insufficient to support comparative claims about discrete-emotion neural distinctiveness or emotion-space dimensionality for fear, anger, sadness, happiness, anxiety, or disgust.
5. The prior fear–happy overlap is materially confounded by multi-condition assignment: the audit reports 207 of 225 happy assignments as multi-condition, often involving competing conditions such as fearful and happy faces.

### 4.2 What this audit does not establish

This audit does not establish:

- That the human brain has two, three, six, or any other fixed number of affective dimensions.
- That any brain region uniquely generates a named emotion.
- That the six-coordinate Emo-AI representation is biologically correct or incorrect.
- That the 49 Class A records are a homogeneous sample suitable for immediate pooled regional analysis.
- That a paper-level label is necessarily a valid contrast-level label.
- That all 49 records have coordinates in one common anatomical reference space.

The two-component SVD result from the earlier exploratory analysis is not a biological dimensionality finding. It was derived from coarse, keyword-based, condition-level regional maps and must not be promoted as such.

## 5. Methodological boundary for subsequent work

The primary evidence unit must be the independently identifiable experimental condition or contrast, not automatically the publication as a whole.

A paper may contain multiple experiments or contrasts. Where those can be individually identified and verified, each may be classified separately. A study must not be excluded wholesale merely because another experiment in the same paper measures a different condition.

The following controls remain mandatory for subsequent analysis:

1. Preserve the original source records and their identifiers.
2. Retain one explicit disposition for every input record; no silent row loss.
3. Keep multi-condition, ambiguous, keyword-only, non-target/control, and unverifiable records quarantined from the primary single-condition dataset.
4. Preserve the exact evidence supporting each Class A decision, including source location and the distinction between abstract-level and full-text evidence.
5. Keep MNI, TAL, and UNKNOWN coordinates separate until coordinate-space provenance and any transformation are documented.
6. Verify atlas template, affine, resolution, and reference-space compatibility before regional assignment.
7. Assess reward and pain subtypes before any pooling.
8. Report the open-access/full-text selection limitation and consider its potential selection bias.
9. Do not infer absence of activation from absence of a reported coordinate.
10. Do not begin dimensionality claims or map the results onto Emo-AI coordinates until the underlying evidence and analysis pipeline pass independent review.

## 6. Required package inventory

The completed-work report states that the package was built at:

`research_outputs/neurosynth_single_condition_audit/`

It reportedly contains all 10 required files, plus `scripts/`, `logs/`, and `SHA256SUMS.txt`. The 10-file inventory is:

1. `verified_single_condition.csv`
2. `multi_condition_quarantine.csv`
3. `ambiguous_quarantine.csv`
4. `keyword_only_quarantine.csv`
5. `non_target_control_quarantine.csv`
6. `unverifiable_quarantine.csv`
7. `classification_audit.csv`
8. `classification_methodology.md`
9. `source_inventory.csv`
10. `verification_report.md`

The report states that 20 of 20 SHA-256 checks passed.

**Package custody note:** These package files have not been copied into this repository by this commit. The inventory is recorded to preserve provenance and define the material required for the independent audit. Do not treat this document as a substitute for the source package, scripts, logs, or hash manifest.

## 7. Governance and architecture status

This milestone records research evidence classification only.

- Emo-AI engine: **unchanged**
- Emo-AI architecture: **unchanged**
- Original Neurosynth-derived attachments: **unchanged**
- Governance state: **unchanged**
- Gate A: **BLOCKED**
- Decision 9: **HOLD**
- Decisions 1, 2, and 7: **unchanged**
- Authorization for engine modification: **none**
- Authorization for architecture modification: **none**

The six-coordinate computational framework remains a separate research hypothesis. No biological mapping, emotion-label assignment, handoff mapping, observer implementation, or dimensionality change is authorized by this milestone.

## 8. Next research phase — better-curated evidence sources

The next task is to identify and assess better-curated, contrast-level datasets with explicit experimental task, condition, contrast, participant, coordinate-space, and source metadata.

Candidate sources to investigate include:

- Neurosynth Compose and NiMARE
- BrainMap (including access and data-use requirements)
- NeuroVault
- OpenNeuro

These are candidates for evaluation, not pre-approved or interchangeable sources. For each source, the next assessment should establish:

1. Whether records are available at experiment/contrast level.
2. Whether condition labels are explicitly curated or inferred from text.
3. Whether contrast definitions and comparator conditions are available.
4. Whether coordinates or images are supplied, and in which reference spaces.
5. Whether participant-level, trial-level, or time-series data are available.
6. Whether the data can support individual-level and temporal analyses.
7. Access restrictions, licensing, citation requirements, and reproducibility constraints.
8. Whether a defensible single-condition subset can be constructed without relying solely on abstract keywords.

No new dataset should be merged into the primary evidence set until its provenance, labels, and measurement unit have been assessed.

## 9. Freeze statement

As of 2026-12-23, Foundation Milestone 001 is frozen as the record of the reported single-condition separation outcome and its current scientific interpretation.

“Frozen” means this milestone is preserved as a versioned research record. It does not mean that the underlying package has passed independent audit, that every Class A record is finally accepted, or that future corrections are prohibited.

Any subsequent correction must be made in a new revision or superseding milestone, with the prior record retained and the reason for change documented. The original exploratory analysis and its outputs must remain preserved as historical artifacts.

**Current disposition:** FROZEN — reported classification outcome; independent artifact and record-level verification pending.

---

*Prepared from the completed-work summary supplied on 2026-12-23. No source package contents were independently re-executed or re-hashed in preparing this record.*
