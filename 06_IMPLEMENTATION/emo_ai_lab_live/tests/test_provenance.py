"""Tests for epistemic provenance isolation (anti-feedback law)."""

import numpy as np

from emo_ai.provenance import (
    EvidenceType,
    ObservationEvent,
    ProvenancePolicy,
    SourceType,
    evaluate_provenance_gate,
)


def test_uncorroborated_model_generated_claim_cannot_drive_state():
    evt = ObservationEvent(
        t_start=0.0,
        t_end=1.0,
        source_type=SourceType.MODEL_GENERATED,
        evidence_type=EvidenceType.SELF_APPRAISAL,
        raw_appraisal=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
        quality=1.0,
        confidence=1.0,
        uncertainty=0.0,
        corroborated=False,
    )
    dec = evaluate_provenance_gate(evt, policy=ProvenancePolicy.STRICT_CORROBORATED)
    assert dec.permitted_for_primary is False
    assert dec.permitted_for_escalation is False
    assert dec.permitted_for_baseline is False
    assert np.all(dec.effective_impulse == 0.0)


def test_low_confidence_or_high_uncertainty_blocked():
    evt = ObservationEvent(
        t_start=0.0,
        t_end=1.0,
        source_type=SourceType.EXTERNAL_OBSERVED,
        evidence_type=EvidenceType.SENSOR,
        raw_appraisal=(0.9, 0.0, 0.0, 0.0, 0.0, 0.0),
        quality=0.8,
        confidence=0.1,
        uncertainty=0.95,
        corroborated=True,
    )
    dec = evaluate_provenance_gate(evt, policy=ProvenancePolicy.STRICT_CORROBORATED)
    assert not dec.permitted_for_primary
    assert np.all(dec.effective_impulse == 0.0)