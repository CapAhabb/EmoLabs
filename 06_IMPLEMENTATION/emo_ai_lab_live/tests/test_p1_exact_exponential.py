"""P1 regressions: closed-form P and B updates for frozen step coefficients."""

import numpy as np
import pytest

from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.coordinates import BoundaryPolicy
from emo_ai.escalation import EscalationConfig
from emo_ai.integration import IntegrationDiagnostics, IntegrationMethod, integrate_step
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.state import ArchitectureType


def _step(E, B, P, dt, *, base_cfg=None, esc_cfg=None, permitted_esc=False,
          permitted_base=False, dwell=0.0):
    return integrate_step(
        np.asarray(E, dtype=float), np.asarray(B, dtype=float), np.asarray(P, dtype=float),
        dt, np.zeros(6), ArchitectureType.B1, 0, permitted_esc, permitted_base, dwell,
        PrimaryConfig(lambda_0=np.full(6, 1e-12), kappa_0=np.zeros(6)),
        base_cfg or BaselineConfig(policy=BaselinePolicy.FROZEN),
        esc_cfg or EscalationConfig(), BoundaryPolicy.STRICT_EXACT,
        IntegrationMethod.EXACT, IntegrationDiagnostics(),
    )


def test_p1_exact_large_dt_escalation_decay_does_not_stall_or_reflect():
    P0 = np.array([0.9])
    esc = EscalationConfig(alpha_down=0.05)
    _, _, P1 = _step([0.8] * 6, [0.2] * 6, P0, 500.0, esc_cfg=esc)
    assert P1[0] == pytest.approx(0.9 * np.exp(-25.0), rel=1e-12, abs=1e-15)
    assert 0.0 <= P1[0] < P0[0]


def test_p1_exact_large_dt_gated_baseline_migration():
    E = np.full(6, 0.8)
    B = np.full(6, 0.2)
    base = BaselineConfig(
        policy=BaselinePolicy.GATED_SLOW_EMA, tau_B=np.full(6, 10.0),
        min_dwell_time=0.0, min_displacement=0.1,
    )
    _, B1, _ = _step(E, B, [0.0], 50.0, base_cfg=base,
                     permitted_base=True, dwell=1.0)
    expected = 0.8 - 0.6 * np.exp(-5.0)
    assert np.allclose(B1, expected, rtol=1e-10, atol=1e-10)
    assert np.all((B1 >= B) & (B1 <= E))


def test_p1_bounded_anchor_restores_even_when_migration_gate_is_closed():
    E = np.full(6, 0.8)
    B = np.full(6, 0.7)
    anchor = np.full(6, 0.25)
    base = BaselineConfig(
        policy=BaselinePolicy.BOUNDED_ANCHOR, tau_B=np.full(6, 10.0),
        tau_anchor=np.full(6, 20.0), B_anchor=anchor,
        min_dwell_time=100.0, min_displacement=0.1,
    )
    _, B1, _ = _step(E, B, [0.0], 40.0, base_cfg=base,
                     permitted_base=False, dwell=0.0)
    expected = 0.25 + (0.7 - 0.25) * np.exp(-2.0)
    assert np.allclose(B1, expected, rtol=1e-12, atol=1e-12)
    assert np.all(B1 < B)


def test_p1_frozen_baseline_remains_unchanged():
    B = np.full(6, 0.2)
    _, B1, _ = _step([0.8] * 6, B, [0.0], 500.0,
                     base_cfg=BaselineConfig(policy=BaselinePolicy.FROZEN),
                     permitted_base=True, dwell=1000.0)
    assert np.array_equal(B1, B)