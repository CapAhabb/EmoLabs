"""Directive 002 — Multi-protocol controlled excitation library (P1-P7)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from emo_ai.state import EmoState
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType


@dataclass(frozen=True)
class ExcitationProtocol:
    protocol_id: str
    name: str
    purpose: str
    initial_state: EmoState
    events: list[ObservationEvent]
    duration: float
    sample_times: list[float]


def build_excitation_library() -> list[ExcitationProtocol]:
    base_init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6, P=0.0)
    elev_p_init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6, P=0.65)

    # P1: Brief high-intensity pulse + full recovery
    p1_times = sorted(set(list(np.arange(0.0, 20.5, 1.0)) + list(np.arange(20.0, 81.0, 4.0))))
    p1 = ExcitationProtocol(
        protocol_id="P1_BRIEF_HIGH",
        name="Brief high-intensity pulse",
        purpose="Identify rapid activation sensitivity (kappa_0) and initial baseline recovery (lambda_0).",
        initial_state=base_init,
        events=[
            ObservationEvent(0.0, 5.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                             (0.95, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
        ],
        duration=80.0,
        sample_times=p1_times,
    )

    # P2: Sustained moderate input
    p2_times = list(np.arange(0.0, 181.0, 5.0))
    p2 = ExcitationProtocol(
        protocol_id="P2_SUSTAINED_MODERATE",
        name="Sustained moderate input",
        purpose="Identify escalation accumulation and E<->P steady-state feedback gain.",
        initial_state=base_init,
        events=[
            ObservationEvent(0.0, 120.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                             (0.28, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
        ],
        duration=180.0,
        sample_times=[float(t) for t in p2_times],
    )

    # P3: Repeated pulses with recovery intervals
    p3_events = [
        ObservationEvent(float(k * 25), float(k * 25 + 10), SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.55, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
        for k in range(5)
    ]
    p3_times = list(np.arange(0.0, 161.0, 4.0))
    p3 = ExcitationProtocol(
        protocol_id="P3_REPEATED_PULSES",
        name="Repeated pulses with recovery",
        purpose="Identify escalation accumulation (alpha_up), retention, and (1-P) saturation.",
        initial_state=base_init,
        events=p3_events,
        duration=160.0,
        sample_times=[float(t) for t in p3_times],
    )

    # P4: Variable-amplitude staircase excitation (straddling theta_rel)
    p4_events = [
        ObservationEvent(0.0, 15.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.08, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
        ObservationEvent(30.0, 45.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.22, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
        ObservationEvent(60.0, 75.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.48, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
        ObservationEvent(90.0, 105.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.88, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
    ]
    p4_times = list(np.arange(0.0, 141.0, 3.0))
    p4 = ExcitationProtocol(
        protocol_id="P4_VARIABLE_AMPLITUDE",
        name="Variable-amplitude excitation",
        purpose="Separate linear kappa_0 from threshold theta_rel and nonlinear P-modulation.",
        initial_state=base_init,
        events=p4_events,
        duration=140.0,
        sample_times=[float(t) for t in p4_times],
    )

    # P5: Escalation buildup followed by extended zero-input recovery
    p5_times = sorted(set(list(np.arange(0.0, 40.0, 5.0)) + list(np.arange(35.0, 181.0, 4.0))))
    p5 = ExcitationProtocol(
        protocol_id="P5_ESCALATION_RECOVERY",
        name="Escalation recovery tail",
        purpose="Isolate alpha_down and mod_lambda decay-slowing during zero-input recovery.",
        initial_state=base_init,
        events=[
            ObservationEvent(0.0, 35.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                             (0.85, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
        ],
        duration=180.0,
        sample_times=[float(t) for t in p5_times],
    )

    # P6: Initial-P variation with identical (E, B) and identical probe
    p6_times = list(np.arange(0.0, 91.0, 3.0))
    p6 = ExcitationProtocol(
        protocol_id="P6_INITIAL_P_VARIATION",
        name="Initial escalation P(0)=0.65 probe",
        purpose="Isolate (mod_lambda, mod_kappa, alpha_down) independently of alpha_up/theta_rel.",
        initial_state=elev_p_init,
        events=[
            ObservationEvent(10.0, 22.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                             (0.45, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
        ],
        duration=90.0,
        sample_times=[float(t) for t in p6_times],
    )

    # P7: Irregular timing & nonuniform sampling
    rng = np.random.default_rng(2026)
    t_cur = 2.0
    p7_events = []
    for amp in (0.72, 0.25, 0.85, 0.40, 0.62):
        dur = float(rng.uniform(3.0, 14.0))
        p7_events.append(
            ObservationEvent(t_cur, t_cur + dur, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                             (amp, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
        )
        t_cur += dur + float(rng.uniform(6.0, 22.0))
    p7_samples = sorted({0.0, *[round(float(x), 2) for x in rng.uniform(0.5, 149.5, size=38)], 150.0})
    p7 = ExcitationProtocol(
        protocol_id="P7_IRREGULAR_TIMING",
        name="Irregular timing & sampling",
        purpose="Verify identifiability robustness under realistic irregular intervals and samples.",
        initial_state=base_init,
        events=p7_events,
        duration=150.0,
        sample_times=p7_samples,
    )

    return [p1, p2, p3, p4, p5, p6, p7]