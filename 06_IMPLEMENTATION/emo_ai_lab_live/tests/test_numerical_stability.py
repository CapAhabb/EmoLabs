"""Tests for numerical integration consistency, step refinement, and long-horizon stability."""

import numpy as np

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.integration import IntegrationMethod
from emo_ai.simulation import SimulationConfig, run_simulation


def test_rk4_euler_exact_convergence_on_architecture_a():
    events = [
        ObservationEvent(
            t_start=0.0,
            t_end=20.0,
            source_type=SourceType.EXTERNAL_OBSERVED,
            evidence_type=EvidenceType.SENSOR,
            raw_appraisal=(0.8, 0.6, 0.0, 0.2, 0.0, 0.0),
            corroborated=True,
        )
    ]
    init = EmoState.create(E=[0.2] * 6, B=[0.2] * 6)

    res_exact = run_simulation(
        init, events, duration=60.0,
        cfg=SimulationConfig(architecture=ArchitectureType.A, dt=0.1, integration_method=IntegrationMethod.EXACT),
    )
    res_rk4 = run_simulation(
        init, events, duration=60.0,
        cfg=SimulationConfig(architecture=ArchitectureType.A, dt=0.1, integration_method=IntegrationMethod.RK4),
    )
    res_rk45 = run_simulation(
        init, events, duration=60.0,
        cfg=SimulationConfig(architecture=ArchitectureType.A, dt=0.1, integration_method=IntegrationMethod.RK45),
    )

    assert np.max(np.abs(res_rk4.E_hist - res_exact.E_hist)) < 1e-7
    assert np.max(np.abs(res_rk45.E_hist - res_exact.E_hist)) < 1e-7


def test_euler_large_dt_instability_detected_and_logged():
    """Verify unstable large-dt Euler overshoot is caught in IntegrationDiagnostics rather than hidden."""
    from emo_ai.primary_dynamics import PrimaryConfig

    events = [
        ObservationEvent(
            t_start=0.0,
            t_end=10.0,
            source_type=SourceType.EXTERNAL_OBSERVED,
            evidence_type=EvidenceType.SENSOR,
            raw_appraisal=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            corroborated=True,
        )
    ]
    init = EmoState.create(E=[0.2] * 6, B=[0.2] * 6)
    stiff_primary = PrimaryConfig(lambda_0=np.full(6, 2.5), kappa_0=np.full(6, 4.0))
    res = run_simulation(
        init, events, duration=10.0,
        cfg=SimulationConfig(
            architecture=ArchitectureType.A,
            primary=stiff_primary,
            dt=1.0,  # lambda*dt = 2.5 > 2 -> Euler stability violation!
            integration_method=IntegrationMethod.EULER,
        ),
    )
    assert res.diagnostics.clip_events > 0