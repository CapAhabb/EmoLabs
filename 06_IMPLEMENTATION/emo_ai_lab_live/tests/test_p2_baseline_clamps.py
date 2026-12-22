"""P2 regressions: hard adaptive-baseline clamps and bounded headroom."""

import numpy as np
import pytest

from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.coordinates import BoundaryPolicy, compute_relative_excursion
from emo_ai.escalation import EscalationConfig
from emo_ai.integration import IntegrationDiagnostics, IntegrationMethod, integrate_step
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.simulation import SimulationConfig
from emo_ai.state import ArchitectureType


@pytest.mark.parametrize("method", [IntegrationMethod.EULER, IntegrationMethod.EXACT, IntegrationMethod.RK45])
def test_p2_adaptive_baseline_hard_clamped_and_diagnostic(method):
    E = np.array([1.0] * 6)
    B = np.array([0.9] * 6)
    P = np.array([0.0])
    base = BaselineConfig(
        policy=BaselinePolicy.GATED_SLOW_EMA, tau_B=np.full(6, 10.0),
        min_dwell_time=0.0, min_displacement=0.01,
        clamp_min=0.05, clamp_max=0.95,
    )
    diag = IntegrationDiagnostics()
    _, B1, _ = integrate_step(
        E, B, P, 100.0, np.zeros(6), ArchitectureType.B1, 0,
        False, True, 1.0, PrimaryConfig(lambda_0=np.full(6, 1e-12)),
        base, EscalationConfig(), BoundaryPolicy.STRICT_EXACT,
        method, diag,
    )
    assert np.all(B1 <= 0.95)
    assert np.all(B1 >= 0.05)
    assert np.all(B1 == pytest.approx(0.95))
    assert diag.clip_events == 1
    assert any("adaptive baseline clamp=[0.050000, 0.950000]" in n for n in diag.notes)


def test_p2_frozen_baseline_is_not_hard_clamped():
    E = np.full(6, 0.8)
    B = np.full(6, 0.99)
    diag = IntegrationDiagnostics()
    _, B1, _ = integrate_step(
        E, B, np.zeros(1), 1.0, np.zeros(6), ArchitectureType.A, 0,
        False, False, 0.0, PrimaryConfig(),
        BaselineConfig(policy=BaselinePolicy.FROZEN), EscalationConfig(),
        BoundaryPolicy.STRICT_EXACT, IntegrationMethod.EXACT, diag,
    )
    assert np.allclose(B1, B)
    assert diag.clip_events == 0


def test_p2_clamped_headroom_bounds_both_directions():
    baseline = np.full(6, 0.99)
    positive = np.full(6, 0.995)
    negative = np.full(6, 0.985)
    pos = compute_relative_excursion(positive, baseline, BoundaryPolicy.CLAMPED_BASELINE)
    neg = compute_relative_excursion(negative, baseline, BoundaryPolicy.CLAMPED_BASELINE)
    assert np.all(pos.effective_B == 0.95)
    assert np.all(neg.effective_B == 0.95)
    assert np.all(pos.R_pos <= 20.0 * np.abs(pos.D) + 1e-12)
    assert np.all(neg.R_neg <= 20.0 * np.abs(neg.D) + 1e-12)
    assert np.all(pos.R_pos <= 1.0) and np.all(neg.R_neg <= 1.0)


def test_p2_escalation_simulations_default_to_clamped_baseline_policy():
    assert SimulationConfig(architecture=ArchitectureType.A).boundary_policy == BoundaryPolicy.STRICT_EXACT
    assert SimulationConfig(architecture=ArchitectureType.B1).boundary_policy == BoundaryPolicy.CLAMPED_BASELINE
    assert SimulationConfig(architecture=ArchitectureType.B2).boundary_policy == BoundaryPolicy.CLAMPED_BASELINE
    assert SimulationConfig(architecture=ArchitectureType.C).boundary_policy == BoundaryPolicy.CLAMPED_BASELINE
    assert SimulationConfig(
        architecture=ArchitectureType.B1, boundary_policy=BoundaryPolicy.STRICT_EXACT
    ).boundary_policy == BoundaryPolicy.STRICT_EXACT


def test_p2_invalid_baseline_clamp_interval_rejected():
    with pytest.raises(ValueError, match="clamp_min and clamp_max"):
        BaselineConfig(clamp_min=0.95, clamp_max=0.05)