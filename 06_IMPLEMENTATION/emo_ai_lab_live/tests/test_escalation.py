"""Tests for candidate escalation architectures B1, B2, B3, and C."""

import numpy as np

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.simulation import SimulationConfig, run_simulation


def test_unsupported_model_claims_cannot_escalate():
    events = [
        ObservationEvent(
            t_start=float(k),
            t_end=float(k + 1),
            source_type=SourceType.MODEL_GENERATED,
            evidence_type=EvidenceType.SELF_APPRAISAL,
            raw_appraisal=(1.0, 0.0, 0.9, 0.0, 0.8, 0.0),
            quality=1.0,
            confidence=1.0,
            uncertainty=0.0,
            corroborated=False,
        )
        for k in range(50)
    ]
    for arch in (ArchitectureType.B1, ArchitectureType.B2, ArchitectureType.B3, ArchitectureType.C):
        p_dim = {ArchitectureType.B1: 1, ArchitectureType.B2: 3, ArchitectureType.B3: 6, ArchitectureType.C: 1}[arch]
        init = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=np.zeros(p_dim))
        res = run_simulation(init, events, duration=50.0, cfg=SimulationConfig(architecture=arch, dt=1.0))
        assert np.allclose(res.P_hist, 0.0)
        assert np.allclose(res.E_hist, 0.2)
        assert np.all(res.mode_hist == 0)


def test_b2_axis_isolation_vs_b1_global_spillover():
    """Verify B2 isolates X-axis escalation from Z-axis, whereas B1 spills across axes."""
    events = [
        ObservationEvent(
            t_start=0.0,
            t_end=40.0,
            source_type=SourceType.EXTERNAL_OBSERVED,
            evidence_type=EvidenceType.SENSOR,
            raw_appraisal=(0.9, 0.0, 0.0, 0.0, 0.0, 0.0),
            corroborated=True,
        ),
        ObservationEvent(
            t_start=45.0,
            t_end=55.0,
            source_type=SourceType.EXTERNAL_OBSERVED,
            evidence_type=EvidenceType.SENSOR,
            raw_appraisal=(0.0, 0.0, 0.0, 0.0, 0.6, 0.0),
            corroborated=True,
        ),
    ]
    init_b1 = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=[0.0])
    init_b2 = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=[0.0, 0.0, 0.0])
    res_b1 = run_simulation(init_b1, events, duration=60.0, cfg=SimulationConfig(architecture=ArchitectureType.B1, dt=1.0))
    res_b2 = run_simulation(init_b2, events, duration=60.0, cfg=SimulationConfig(architecture=ArchitectureType.B2, dt=1.0))

    # In B2, Z-axis escalation stays near zero until Z stimulus arrives; X-axis escalation does not sensitize Z
    assert res_b2.P_hist[40, 0] > 0.3
    assert res_b2.P_hist[40, 2] == 0.0
    # Z peak under B1 (sensitized by X escalation) exceeds Z peak under B2
    assert np.max(res_b1.E_hist[45:, 4]) > np.max(res_b2.E_hist[45:, 4])


def test_hybrid_mode_hysteresis_and_recovery():
    events = [
        ObservationEvent(
            t_start=0.0,
            t_end=40.0,
            source_type=SourceType.EXTERNAL_OBSERVED,
            evidence_type=EvidenceType.SENSOR,
            raw_appraisal=(1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            corroborated=True,
        )
    ]
    init = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=[0.0])
    res = run_simulation(init, events, duration=650.0, cfg=SimulationConfig(architecture=ArchitectureType.C, dt=1.0))
    assert np.any(res.mode_hist == 1)
    # Analytical clearance from ~0.85 to <=0.20 at alpha_down_mode1=0.003 takes ~482s + 10s dwell (~532s total)
    assert res.mode_hist[-1] == 0