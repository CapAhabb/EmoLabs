"""Regression tests for stabilization defects reproduced in STAB-001 through STAB-003."""

import numpy as np
import pytest

from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.provenance import (
    EvidenceType,
    ObservationEvent,
    ProvenancePolicy,
    SourceType,
    evaluate_provenance_gate,
)
from emo_ai.simulation import SimulationConfig, run_simulation
from emo_ai.state import ArchitectureType, EmoState, convert_state_for_arch


@pytest.mark.parametrize(
    ("architecture", "bad_p"),
    [
        (ArchitectureType.A, [0.2, 0.4, 0.6]),
        (ArchitectureType.B1, [0.2, 0.4, 0.6]),
        (ArchitectureType.B2, [0.2, 0.4, 0.6, 0.8, 0.1, 0.3]),
        (ArchitectureType.B3, [0.2, 0.4, 0.6]),
        (ArchitectureType.C, [0.2, 0.4, 0.6]),
    ],
)
def test_incompatible_initial_escalation_shape_is_rejected(architecture, bad_p):
    initial = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=bad_p)
    cfg = SimulationConfig(
        architecture=architecture,
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
    )

    with pytest.raises(ValueError, match="initial_state.P has shape"):
        run_simulation(initial, [], duration=0.0, cfg=cfg)


def test_scalar_initial_escalation_requires_explicit_conversion():
    initial = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=0.35)
    cfg = SimulationConfig(architecture=ArchitectureType.B3,
                           baseline=BaselineConfig(policy=BaselinePolicy.FROZEN))
    with pytest.raises(ValueError, match="initial_state.P has shape"):
        run_simulation(initial, [], duration=0.0, cfg=cfg)
    converted = convert_state_for_arch(initial, ArchitectureType.B3, p_policy="broadcast")
    result = run_simulation(converted, [], duration=0.0, cfg=cfg)
    assert result.final_state.P.shape == (6,)
    assert np.array_equal(result.final_state.P, np.full(6, 0.35))


def test_corroborated_model_generated_event_cannot_drive_state():
    event = ObservationEvent(
        t_start=0.0,
        t_end=1.0,
        source_type=SourceType.MODEL_GENERATED,
        evidence_type=EvidenceType.SELF_APPRAISAL,
        raw_appraisal=(0.9, 0.0, 0.0, 0.0, 0.0, 0.0),
        quality=1.0,
        confidence=1.0,
        uncertainty=0.0,
        corroborated=True,
        significance=0.0,
    )

    decision = evaluate_provenance_gate(event, policy=ProvenancePolicy.STRICT_CORROBORATED)

    assert decision.permitted_for_primary is False
    assert decision.permitted_for_escalation is False
    assert decision.permitted_for_baseline is False
    assert np.array_equal(decision.effective_impulse, np.zeros(6))
    assert decision.rejection_reason == "model_generated_not_direct_evidence"


def test_corroborated_model_generated_event_has_no_simulation_effect():
    event = ObservationEvent(
        t_start=0.0,
        t_end=1.0,
        source_type=SourceType.MODEL_GENERATED,
        evidence_type=EvidenceType.SELF_APPRAISAL,
        raw_appraisal=(0.9, 0.0, 0.0, 0.0, 0.0, 0.0),
        quality=1.0,
        confidence=1.0,
        uncertainty=0.0,
        corroborated=True,
        significance=0.0,
    )
    initial = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=0.0)
    cfg = SimulationConfig(
        architecture=ArchitectureType.B1,
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
    )

    result = run_simulation(initial, [event], duration=1.0, cfg=cfg)

    assert np.array_equal(result.final_state.E, initial.E)
    assert np.array_equal(result.final_state.P, np.zeros(1))
    assert result.snapshots[-1].accepted_evidence_count == 0
    assert result.snapshots[-1].rejected_uncorroborated_count > 0