"""Hypothesis stateful RuleBasedStateMachine testing arbitrary action sequences."""

import numpy as np
from hypothesis import settings, strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.coordinates import BoundaryPolicy, compute_relative_excursion
from emo_ai.provenance import EvidenceType, ObservationEvent, ProvenancePolicy, SourceType
from emo_ai.integration import IntegrationMethod
from emo_ai.simulation import SimulationConfig, run_simulation


class EmoAIStateMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.arch = ArchitectureType.B1
        self.state = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=0.0)
        self.cfg = SimulationConfig(
            architecture=self.arch,
            boundary_policy=BoundaryPolicy.STRICT_EXACT,
            provenance_policy=ProvenancePolicy.STRICT_CORROBORATED,
            integration_method=IntegrationMethod.RK4,
            dt=0.5,
        )

    @rule(
        dt=st.floats(min_value=0.1, max_value=15.0, allow_nan=False),
        app=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False), min_size=6, max_size=6),
        src=st.sampled_from(list(SourceType)),
        corr=st.booleans(),
        qual=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    )
    def apply_step(self, dt, app, src, corr, qual):
        ev = ObservationEvent(
            t_start=self.state.t,
            t_end=self.state.t + dt,
            source_type=src,
            evidence_type=EvidenceType.SENSOR if src != SourceType.MODEL_GENERATED else EvidenceType.SELF_APPRAISAL,
            raw_appraisal=tuple(app),
            quality=qual,
            confidence=0.9,
            uncertainty=0.1,
            corroborated=corr,
        )
        prev_P = float(self.state.P[0])
        res = run_simulation(self.state, [ev], duration=dt, cfg=self.cfg, resume=True)
        self.state = res.final_state

        # Epistemic invariant: uncorroborated model claim cannot raise P
        if src == SourceType.MODEL_GENERATED and not corr:
            assert float(self.state.P[0]) <= prev_P + 1e-12

    @rule(dt=st.floats(min_value=0.5, max_value=30.0, allow_nan=False))
    def quiet_recovery(self, dt):
        prev_P = float(self.state.P[0])
        res = run_simulation(self.state, [], duration=dt, cfg=self.cfg, resume=True)
        self.state = res.final_state
        # Under zero input, escalation must decay monotonically
        assert float(self.state.P[0]) <= prev_P + 1e-12

    @invariant()
    def domain_and_excursion_invariants(self):
        assert np.all(np.isfinite(self.state.E)) and np.all((self.state.E >= 0.0) & (self.state.E <= 1.0))
        assert np.all(np.isfinite(self.state.B)) and np.all((self.state.B >= 0.0) & (self.state.B <= 1.0))
        assert np.all(np.isfinite(self.state.P)) and np.all((self.state.P >= 0.0) & (self.state.P <= 1.0))
        exc = compute_relative_excursion(self.state.E, self.state.B, policy=BoundaryPolicy.STRICT_EXACT)
        assert np.all(np.isfinite(exc.R_pos)) and np.all(np.isfinite(exc.R_neg))


TestEmoAIStateful = EmoAIStateMachine.TestCase
TestEmoAIStateful.settings = settings(max_examples=25, stateful_step_count=15, deadline=None)