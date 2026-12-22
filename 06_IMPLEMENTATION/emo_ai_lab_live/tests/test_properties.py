"""Property-based fuzzing with Hypothesis across all architectures and irregular inputs."""

import numpy as np
from hypothesis import given, settings, strategies as st

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.coordinates import BoundaryPolicy
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig
from emo_ai.integration import IntegrationMethod
from emo_ai.simulation import SimulationConfig, run_simulation


@st.composite
def random_events_strategy(draw, duration: float = 40.0):
    n_events = draw(st.integers(min_value=0, max_value=8))
    events = []
    for idx in range(n_events):
        t0 = draw(st.floats(min_value=0.0, max_value=duration - 0.5, allow_nan=False))
        t1 = draw(st.floats(min_value=t0 + 0.1, max_value=duration, allow_nan=False))
        src = draw(st.sampled_from(list(SourceType)))
        ev_type = draw(st.sampled_from(list(EvidenceType)))
        app = tuple(draw(st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False), min_size=6, max_size=6)))
        qual = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
        conf = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
        unc = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
        corr = draw(st.booleans())
        events.append(
            ObservationEvent(
                t_start=t0, t_end=t1, source_type=src, evidence_type=ev_type,
                raw_appraisal=app, quality=qual, confidence=conf, uncertainty=unc,
                corroborated=corr, event_id=f"fuzz_{idx}",
            )
        )
    return events


@settings(max_examples=40, deadline=None)
@given(
    arch=st.sampled_from(list(ArchitectureType)),
    E0=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False), min_size=6, max_size=6),
    B0=st.lists(
        st.one_of(st.just(0.0), st.just(1.0), st.floats(min_value=0.0, max_value=1.0, allow_nan=False)),
        min_size=6, max_size=6,
    ),
    lam=st.floats(min_value=0.005, max_value=0.5, allow_nan=False),
    kap=st.floats(min_value=0.01, max_value=0.8, allow_nan=False),
    alpha_up=st.floats(min_value=0.0, max_value=0.3, allow_nan=False),
    alpha_down=st.floats(min_value=0.001, max_value=0.1, allow_nan=False),
    events=random_events_strategy(duration=40.0),
)
def test_fuzz_bounded_finite_deterministic_all_architectures(
    arch, E0, B0, lam, kap, alpha_up, alpha_down, events
):
    p_dim = {ArchitectureType.A: 1, ArchitectureType.B1: 1, ArchitectureType.B2: 3,
             ArchitectureType.B3: 6, ArchitectureType.C: 1}[arch]
    init = EmoState.create(E=E0, B=B0, P=np.zeros(p_dim))
    cfg = SimulationConfig(
        architecture=arch,
        primary=PrimaryConfig(lambda_0=np.full(6, lam), kappa_0=np.full(6, kap)),
        escalation=EscalationConfig(alpha_up=alpha_up, alpha_down=alpha_down),
        boundary_policy=BoundaryPolicy.STRICT_EXACT,
        integration_method=IntegrationMethod.RK4,
        dt=0.5,
    )
    res1 = run_simulation(init, events, duration=40.0, cfg=cfg)
    res2 = run_simulation(init, events, duration=40.0, cfg=cfg)

    assert np.all(np.isfinite(res1.E_hist)) and np.all((res1.E_hist >= 0.0) & (res1.E_hist <= 1.0))
    assert np.all(np.isfinite(res1.B_hist)) and np.all((res1.B_hist >= 0.0) & (res1.B_hist <= 1.0))
    assert np.all(np.isfinite(res1.P_hist)) and np.all((res1.P_hist >= 0.0) & (res1.P_hist <= 1.0))
    # Strict determinism
    assert np.array_equal(res1.E_hist, res2.E_hist)
    assert np.array_equal(res1.P_hist, res2.P_hist)