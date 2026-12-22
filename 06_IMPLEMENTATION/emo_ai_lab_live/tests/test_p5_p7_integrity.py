import numpy as np
import pytest

from emo_ai.state import ArchitectureType, EmoState, convert_state_for_arch
from emo_ai.baselines import BaselineConfig, BaselinePolicy, compute_baseline_derivative
from emo_ai.provenance import ObservationEvent, EvidenceType, SourceType
from emo_ai.simulation import SimulationConfig, run_simulation
from emo_ai.integration import IntegrationMethod


def event(start, end, appraisal, eid, corroborated=True):
    return ObservationEvent(start, end, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                            tuple(appraisal), corroborated=corroborated, event_id=eid)


def test_p5_coordinate_dwell_gates_independently():
    cfg = BaselineConfig(policy=BaselinePolicy.GATED_SLOW_EMA, min_dwell_time=30.0,
                         min_displacement=0.1)
    E = np.array([0.8, 0.2, 0.2, 0.2, 0.8, 0.2])
    B = np.full(6, 0.2)
    d = compute_baseline_derivative(E, B, np.array([1,0,0,0,0,0], bool),
                                    np.array([35,0,0,0,0,0]), cfg)
    assert d[0] > 0 and np.all(d[1:] == 0)


@pytest.mark.parametrize("bad", [[-1]*6, [float("nan")]*6, [0]*5, [float("inf")]*6])
def test_p5_invalid_dwell_rejected(bad):
    with pytest.raises(ValueError):
        EmoState.create(E=[.2]*6, B=[.2]*6, baseline_dwell_time=bad)


def test_p6_architecture_shape_is_not_silently_broadcast():
    state = EmoState.create(E=[.2]*6, B=[.2]*6, P=[.2])
    with pytest.raises(ValueError, match="shape"):
        run_simulation(state, [], 1, SimulationConfig(architecture=ArchitectureType.B2))


def test_p6_explicit_conversion_and_resume_clock():
    state = EmoState.create(E=[.2]*6, B=[.2]*6, P=[.2], t=0, sequence=0)
    b2 = convert_state_for_arch(state, ArchitectureType.B2, p_policy="broadcast")
    assert b2.P.shape == (3,) and np.all(b2.P == .2)
    cfg = SimulationConfig(architecture=ArchitectureType.B1, dt=1)
    first = run_simulation(state, [], 2, cfg)
    with pytest.raises(ValueError, match="resume=True"):
        run_simulation(first.final_state, [], 2, cfg)
    second = run_simulation(first.final_state, [], 2, cfg, resume=True)
    assert second.t_hist[0] == pytest.approx(2.0)
    assert second.t_hist[-1] == pytest.approx(4.0)
    assert second.final_state.sequence == 4


def test_p7_duplicate_ids_rejected_and_drops_reported():
    state = EmoState.create(E=[.2]*6, B=[.2]*6, P=[0.0])
    cfg = SimulationConfig(architecture=ArchitectureType.B1)
    e = event(0, 1, [.2]*6, "same")
    with pytest.raises(ValueError, match="Duplicate event_id"):
        run_simulation(state, [e, e], 1, cfg)
    dropped = event(2, 3, [.2]*6, "outside")
    result = run_simulation(state, [dropped], 1, cfg)
    assert result.diagnostics.dropped_events == 1
    assert any("Dropped event" in n for n in result.diagnostics.notes)


def test_p7_baseline_permission_does_not_piggyback_across_coordinates():
    state = EmoState.create(E=[.8,.2,.2,.2,.8,.2], B=[.2]*6,
                            P=[0.0], baseline_dwell_time=[40,0,0,0,0,0])
    trusted_x = event(0, 2, [.05,0,0,0,0,0], "trusted-x")
    untrusted_z = event(0, 2, [0,0,0,0,.8,0], "untrusted-z", corroborated=False)
    cfg = SimulationConfig(architecture=ArchitectureType.B1, dt=1)
    result = run_simulation(state, [trusted_x, untrusted_z], 2, cfg)
    assert result.B_hist[-1, 4] == pytest.approx(.2)
    assert result.B_hist[-1, 0] > .2
    assert np.all((result.E_hist >= 0) & (result.E_hist <= 1))

@pytest.mark.parametrize('method', list(IntegrationMethod))
def test_p5_fresh_coordinate_cannot_borrow_mature_dwell(method):
    state = EmoState.create(E=[.2]*6, B=[.2]*6, P=[0.0])
    x = event(0, 35, [.9,0,0,0,0,0], 'long-x')
    z = event(35, 40, [0,0,0,0,.9,0], 'fresh-z')
    cfg = SimulationConfig(architecture=ArchitectureType.B1, dt=1,
                           integration_method=method,
                           baseline=BaselineConfig(policy=BaselinePolicy.GATED_SLOW_EMA,
                                                   min_dwell_time=30, min_displacement=.1))
    result = run_simulation(state, [x,z], 40, cfg)
    assert result.B_hist[-1,0] > .2
    assert result.B_hist[-1,4] == pytest.approx(.2)
    assert result.final_state.baseline_dwell_time[4] == pytest.approx(4.0)