"""P4 regressions: only active corroborated events can drive escalation."""

import numpy as np
import pytest

from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.coordinates import BoundaryPolicy
from emo_ai.escalation import EscalationConfig, compute_escalation_derivative
from emo_ai.integration import IntegrationDiagnostics, IntegrationMethod, integrate_step
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.provenance import EvidenceType, ObservationEvent, ProvenancePolicy, SourceType, evaluate_provenance_gate
from emo_ai.simulation import SimulationConfig, run_simulation
from emo_ai.state import ArchitectureType, EmoState


def test_p4_residual_high_excursion_without_event_only_decays_at_alpha_down():
    esc = EscalationConfig(alpha_down=0.02)
    P0 = np.array([0.8])
    R_pos = np.ones(6)
    derivative = compute_escalation_derivative(
        P0, R_pos, np.zeros(6), ArchitectureType.B1, 0, False, esc
    )
    assert derivative[0] == pytest.approx(-0.02 * 0.8)

    _, _, P1 = integrate_step(
        np.array([0.9] * 6), np.array([0.2] * 6), P0, 10.0, np.zeros(6),
        ArchitectureType.B1, 0, False, False, 0.0,
        PrimaryConfig(lambda_0=np.full(6, 1e-12), kappa_0=np.zeros(6)),
        BaselineConfig(policy=BaselinePolicy.FROZEN), esc,
        BoundaryPolicy.STRICT_EXACT, IntegrationMethod.EXACT, IntegrationDiagnostics(),
    )
    assert P1[0] == pytest.approx(0.8 * np.exp(-0.2), rel=1e-12)


def test_p4_active_event_can_drive_then_gate_closes_immediately_after_event():
    event = ObservationEvent(
        0.0, 2.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
        (0.8, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True,
    )
    initial = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=0.0)
    cfg = SimulationConfig(
        architecture=ArchitectureType.B1,
        primary=PrimaryConfig(lambda_0=np.full(6, 0.001), kappa_0=np.full(6, 0.5)),
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
        escalation=EscalationConfig(alpha_down=0.02),
        integration_method=IntegrationMethod.EXACT,
        dt=1.0,
    )
    result = run_simulation(initial, [event], duration=5.0, cfg=cfg)
    assert result.P_hist[2, 0] > result.P_hist[0, 0]
    # Residual excursion is still above theta_rel after the event ends.
    assert result.snapshots[2].R_pos[0] > cfg.escalation.theta_rel[0]
    # The first no-event step has no forcing and follows the exact decay law.
    assert result.P_hist[3, 0] == pytest.approx(
        result.P_hist[2, 0] * np.exp(-cfg.escalation.alpha_down), rel=1e-12
    )
    assert np.all(np.diff(result.P_hist[2:, 0]) < 0.0)


def test_p4_uncorroborated_external_event_may_drive_primary_but_not_escalation():
    event = ObservationEvent(
        0.0, 2.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
        (0.8, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=False,
    )
    decision = evaluate_provenance_gate(event, ProvenancePolicy.STRICT_CORROBORATED)
    assert decision.permitted_for_primary is True
    assert decision.permitted_for_escalation is False
    assert decision.permitted_for_baseline is False

    initial = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=0.0)
    cfg = SimulationConfig(
        architecture=ArchitectureType.B1,
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
        integration_method=IntegrationMethod.EXACT,
        dt=1.0,
    )
    result = run_simulation(initial, [event], duration=2.0, cfg=cfg)
    assert result.final_state.E[0] > initial.E[0]
    assert np.all(result.P_hist == 0.0)


def test_p4_unfiltered_control_remains_an_explicit_negative_control():
    event = ObservationEvent(
        0.0, 1.0, SourceType.MODEL_GENERATED, EvidenceType.SELF_APPRAISAL,
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=False,
    )
    decision = evaluate_provenance_gate(event, ProvenancePolicy.UNFILTERED_CONTROL)
    assert decision.permitted_for_escalation is True


def test_p4_uncorroborated_impulse_cannot_leak_into_escalation_when_another_event_is_corroborated():
    corroborated_gate_only = ObservationEvent(
        0.0, 2.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True,
    )
    uncorroborated_impulse = ObservationEvent(
        0.0, 2.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
        (0.9, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=False,
    )
    initial = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=0.0)
    cfg = SimulationConfig(
        architecture=ArchitectureType.B1,
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
        escalation=EscalationConfig(use_r_feedback=False, use_coincidence=False, shock_eta=1.0),
        integration_method=IntegrationMethod.EXACT,
        dt=1.0,
    )
    result = run_simulation(
        initial, [corroborated_gate_only, uncorroborated_impulse], duration=2.0, cfg=cfg
    )
    assert result.final_state.E[0] > initial.E[0]
    assert np.all(result.P_hist == 0.0)


def test_p4_rejected_quarantined_impulses_never_enter_primary_aggregate():
    accepted = ObservationEvent(
        0.0, 1.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
        (0.15, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True,
    )
    rejected = ObservationEvent(
        0.0, 1.0, SourceType.MODEL_GENERATED, EvidenceType.SELF_APPRAISAL,
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True,
    )
    initial = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=0.0)
    cfg = SimulationConfig(
        architecture=ArchitectureType.B1,
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
        integration_method=IntegrationMethod.EXACT,
        dt=0.5,
    )
    accepted_only = run_simulation(initial, [accepted], duration=1.0, cfg=cfg)
    accepted_plus_rejected = run_simulation(initial, [accepted, rejected], duration=1.0, cfg=cfg)
    assert np.allclose(accepted_plus_rejected.final_state.E, accepted_only.final_state.E)
    assert np.allclose(accepted_plus_rejected.final_state.P, accepted_only.final_state.P)
    assert accepted_plus_rejected.snapshots[-1].accepted_evidence_count == 2
    assert accepted_plus_rejected.snapshots[-1].rejected_uncorroborated_count == 2