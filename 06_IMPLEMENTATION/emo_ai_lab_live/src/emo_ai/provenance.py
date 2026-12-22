"""Provenance and epistemic isolation gates for input events."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import numpy as np
from numpy.typing import NDArray

from .state import validate_vector6


class SourceType(str, Enum):
    EXTERNAL_OBSERVED = "external_observed"
    SUBJECT_REPORTED = "subject_reported"
    MODEL_GENERATED = "model_generated"


class EvidenceType(str, Enum):
    """Validated evidence metadata reserved for future calibrated policy rules.

    Current v0.1 gating uses source_type, corroboration, quality, confidence, and
    uncertainty; EvidenceType does not independently promote or weight an event.
    """
    SENSOR = "sensor"
    TOOL_LOG = "tool_log"
    HUMAN_CORROBORATED = "human_corroborated"
    SELF_APPRAISAL = "self_appraisal"
    SYNTHETIC = "synthetic"


class ProvenancePolicy(str, Enum):
    """Isolates UNRESOLVED-04 input-to-stimulus weighting policy."""

    STRICT_CORROBORATED = "strict_corroborated"
    BINARY_TRUSTED_ONLY = "binary_trusted_only"
    UNFILTERED_CONTROL = "unfiltered_control"  # Negative control ONLY to verify self-reinforcing failure


@dataclass(frozen=True)
class ObservationEvent:
    """Single provenance-annotated input event over interval [t_start, t_end]."""

    t_start: float
    t_end: float
    source_type: SourceType
    evidence_type: EvidenceType
    raw_appraisal: tuple[float, float, float, float, float, float]
    quality: float = 1.0
    confidence: float = 1.0
    uncertainty: float = 0.0
    corroborated: bool = True
    significance: float = 0.5  # validated metadata; reserved_for_future_policy
    event_id: str = ""

    def __post_init__(self) -> None:
        if self.t_start < 0.0 or self.t_end < self.t_start:
            raise ValueError(f"Invalid event interval [{self.t_start}, {self.t_end}]")
        validate_vector6(list(self.raw_appraisal), "raw_appraisal")
        for fname in ("quality", "confidence", "uncertainty", "significance"):
            val = getattr(self, fname)
            if not np.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError(f"{fname} must be in [0, 1], got {val}")


@dataclass(frozen=True)
class ProvenanceDecision:
    permitted_for_primary: bool
    permitted_for_escalation: bool
    permitted_for_baseline: bool
    effective_impulse: NDArray[np.float64]
    rejection_reason: str | None = None


def evaluate_provenance_gate(
    event: ObservationEvent,
    policy: ProvenancePolicy = ProvenancePolicy.STRICT_CORROBORATED,
    min_quality: float = 0.25,
    min_confidence: float = 0.25,
    max_uncertainty: float = 0.85,
) -> ProvenanceDecision:
    """Return separate primary/escalation/baseline permissions for one event.

    Under standard policies, primary acceptance does not imply escalation permission:
    escalation additionally requires corroboration. UNFILTERED_CONTROL bypasses all
    provenance restrictions as an explicit negative control only.
    """
    appraisal = np.asarray(event.raw_appraisal, dtype=np.float64)

    if policy == ProvenancePolicy.UNFILTERED_CONTROL:
        weight = event.quality * event.confidence * (1.0 - event.uncertainty)
        return ProvenanceDecision(
            permitted_for_primary=True,
            permitted_for_escalation=True,
            permitted_for_baseline=True,
            effective_impulse=weight * appraisal,
            rejection_reason=None,
        )

    # Provenance firewall: model output is an interpretation/claim, never a direct
    # state-driving observation. Independent corroborating evidence must be represented
    # as its own event with its own source provenance; a boolean cannot promote model output.
    if event.source_type == SourceType.MODEL_GENERATED:
        return ProvenanceDecision(
            permitted_for_primary=False,
            permitted_for_escalation=False,
            permitted_for_baseline=False,
            effective_impulse=np.zeros(6, dtype=np.float64),
            rejection_reason="model_generated_not_direct_evidence",
        )

    if event.quality < min_quality or event.confidence < min_confidence or event.uncertainty > max_uncertainty:
        return ProvenanceDecision(
            permitted_for_primary=False,
            permitted_for_escalation=False,
            permitted_for_baseline=False,
            effective_impulse=np.zeros(6, dtype=np.float64),
            rejection_reason="below_quality_confidence_or_above_uncertainty_threshold",
        )

    if policy == ProvenancePolicy.BINARY_TRUSTED_ONLY:
        weight = 1.0
    else:
        weight = event.quality * event.confidence * (1.0 - event.uncertainty)

    can_shift_baseline = bool(
        event.corroborated
        and event.source_type != SourceType.MODEL_GENERATED
        and event.quality >= 0.5
        and event.confidence >= 0.5
    )

    return ProvenanceDecision(
        permitted_for_primary=True,
        permitted_for_escalation=bool(event.corroborated),
        permitted_for_baseline=can_shift_baseline,
        effective_impulse=weight * appraisal,
        rejection_reason=None,
    )