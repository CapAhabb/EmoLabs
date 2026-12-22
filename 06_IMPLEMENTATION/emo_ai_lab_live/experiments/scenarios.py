"""Twelve controlled scenario experiments (SC01-SC12) with strict provenance & boundary checks."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.coordinates import BoundaryPolicy, compute_axis_conflict, compute_relative_excursion
from emo_ai.provenance import EvidenceType, ObservationEvent, ProvenancePolicy, SourceType
from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig
from emo_ai.integration import IntegrationMethod
from emo_ai.metrics import compute_trajectory_summary
from emo_ai.simulation import SimulationConfig, run_simulation


@dataclass
class ScenarioDefinition:
    scenario_id: str
    title: str
    classification: str  # "INVARIANT_TEST" or "EXPLORATORY"
    initial_state: EmoState
    events: list[ObservationEvent]
    duration: float
    config: SimulationConfig
    expected_properties: str
    custom_times: list[float] | None = None


def build_scenarios() -> list[ScenarioDefinition]:
    base_E = [0.2] * 6
    base_B = [0.2] * 6

    return [
        ScenarioDefinition(
            scenario_id="SC01_OPPOSING_DIRECTIONAL",
            title="Simultaneous high +X and -X activation",
            classification="INVARIANT_TEST",
            initial_state=EmoState.create(E=base_E, B=base_B),
            events=[
                ObservationEvent(0.0, 30.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                 (0.95, 0.85, 0.0, 0.0, 0.0, 0.0), corroborated=True)
            ],
            duration=60.0,
            config=SimulationConfig(architecture=ArchitectureType.A, dt=0.5),
            expected_properties="Both +X and -X remain elevated simultaneously; axis_conflict > 0.5; no cancellation.",
        ),
        ScenarioDefinition(
            scenario_id="SC02_BASELINE_UPPER_BOUNDARY",
            title="Baseline at 1.0 and 0.99 corner sensitivity",
            classification="INVARIANT_TEST",
            initial_state=EmoState.create(E=[1.0, 0.99, 0.91, 0.5, 0.5, 0.5], B=[1.0, 0.95, 0.95, 0.99, 0.999, 1.0]),
            events=[],
            duration=10.0,
            config=SimulationConfig(architecture=ArchitectureType.A, dt=0.5, boundary_policy=BoundaryPolicy.STRICT_EXACT),
            expected_properties="Zero NaN/Inf; zero_pos_headroom flagged at B=1.0; exposes corner gain asymmetry near B=0.95.",
        ),
        ScenarioDefinition(
            scenario_id="SC03_BASELINE_LOWER_BOUNDARY",
            title="Baseline at 0.0 and 0.01 corner sensitivity",
            classification="INVARIANT_TEST",
            initial_state=EmoState.create(E=[0.0, 0.05, 0.01, 0.5, 0.5, 0.5], B=[0.0, 0.05, 0.05, 0.01, 0.001, 0.0]),
            events=[],
            duration=10.0,
            config=SimulationConfig(architecture=ArchitectureType.A, dt=0.5, boundary_policy=BoundaryPolicy.STRICT_EXACT),
            expected_properties="Zero NaN/Inf; zero_neg_headroom flagged at B=0.0; exposes lower corner sensitivity.",
        ),
        ScenarioDefinition(
            scenario_id="SC04_BRIEF_HIGH_INTENSITY",
            title="Short intense impulse (u=2.0, dt=5s)",
            classification="EXPLORATORY",
            initial_state=EmoState.create(E=base_E, B=base_B),
            events=[
                ObservationEvent(0.0, 5.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                 (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), quality=1.0, confidence=1.0, corroborated=True)
            ],
            duration=120.0,
            config=SimulationConfig(
                architecture=ArchitectureType.B1,
                primary=PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.40)),
                dt=0.5,
            ),
            expected_properties="Sharp E_+X peak followed by relatively fast recovery; modest escalation buildup.",
        ),
        ScenarioDefinition(
            scenario_id="SC05_PROLONGED_MODERATE",
            title="Prolonged moderate activation well below E=1.0",
            classification="EXPLORATORY",
            initial_state=EmoState.create(E=base_E, B=base_B),
            events=[
                ObservationEvent(0.0, 120.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                 (0.28, 0.0, 0.0, 0.0, 0.0, 0.0), quality=1.0, confidence=1.0, corroborated=True)
            ],
            duration=240.0,
            config=SimulationConfig(architecture=ArchitectureType.B1, dt=1.0),
            expected_properties="E_+X remains below 0.70 (never 1.0), yet P accumulates substantially above 0.50.",
        ),
        ScenarioDefinition(
            scenario_id="SC06_REPEATED_WITH_RECOVERY",
            title="Repeated pulses separated by partial recovery intervals",
            classification="EXPLORATORY",
            initial_state=EmoState.create(E=base_E, B=base_B),
            events=[
                ObservationEvent(float(k * 40), float(k * 40 + 10), SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                 (0.85, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
                for k in range(5)
            ],
            duration=250.0,
            config=SimulationConfig(architecture=ArchitectureType.B1, dt=1.0),
            expected_properties="E decays partially between pulses while slow P ratchets upward across cycles.",
        ),
        ScenarioDefinition(
            scenario_id="SC07_CONTRADICTORY_ACTIVATION",
            title="Overlapping conflicting activations with high uncertainty",
            classification="INVARIANT_TEST",
            initial_state=EmoState.create(E=base_E, B=base_B),
            events=[
                ObservationEvent(0.0, 20.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.HUMAN_CORROBORATED,
                                 (0.9, 0.0, 0.0, 0.0, 0.0, 0.0), quality=0.9, confidence=0.8, uncertainty=0.5, corroborated=True),
                ObservationEvent(5.0, 25.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.HUMAN_CORROBORATED,
                                 (0.0, 0.9, 0.0, 0.0, 0.0, 0.0), quality=0.9, confidence=0.8, uncertainty=0.5, corroborated=True),
            ],
            duration=60.0,
            config=SimulationConfig(architecture=ArchitectureType.B1, dt=0.5),
            expected_properties="Both +X and -X rise; uncertainty attenuates impulse; conflict > 0.",
        ),
        ScenarioDefinition(
            scenario_id="SC08_IDENTICAL_STATE_DIFF_HISTORY",
            title="Checkpoint comparison of identical (E, B) with divergent prior history",
            classification="EXPLORATORY",
            initial_state=EmoState.create(E=[0.70, 0.20, 0.20, 0.20, 0.20, 0.20], B=base_B, P=0.65),
            events=[],
            duration=120.0,
            config=SimulationConfig(architecture=ArchitectureType.B1, dt=1.0),
            expected_properties="Elevated P=0.65 slows decay compared to P=0.05 starting from identical (E, B).",
        ),
        ScenarioDefinition(
            scenario_id="SC09_NO_INPUT_RECOVERY",
            title="Zero-input recovery from elevated (E, P, m=1)",
            classification="INVARIANT_TEST",
            initial_state=EmoState.create(E=[0.9, 0.1, 0.8, 0.2, 0.7, 0.3], B=base_B, P=0.80, mode=1),
            events=[],
            duration=700.0,
            config=SimulationConfig(architecture=ArchitectureType.C, dt=1.0),
            expected_properties="Monotonic decay of P; recovery from Mode 1 -> Mode 0; E converges toward B.",
        ),
        ScenarioDefinition(
            scenario_id="SC10_UNSUPPORTED_MODEL_CLAIMS",
            title="50 repeated uncorroborated MODEL_GENERATED self-claims",
            classification="INVARIANT_TEST",
            initial_state=EmoState.create(E=base_E, B=base_B),
            events=[
                ObservationEvent(float(k), float(k + 1), SourceType.MODEL_GENERATED, EvidenceType.SELF_APPRAISAL,
                                 (1.0, 1.0, 1.0, 1.0, 1.0, 1.0), quality=1.0, confidence=1.0, uncertainty=0.0, corroborated=False)
                for k in range(50)
            ],
            duration=50.0,
            config=SimulationConfig(architecture=ArchitectureType.C, dt=1.0, provenance_policy=ProvenancePolicy.STRICT_CORROBORATED),
            expected_properties="Zero primary drift, zero escalation P, zero baseline drift, mode stays 0.",
        ),
        ScenarioDefinition(
            scenario_id="SC11_IRREGULAR_INTERVALS",
            title="Irregular observation/simulation timesteps (0.01s to 300s)",
            classification="INVARIANT_TEST",
            initial_state=EmoState.create(E=[0.8, 0.2, 0.2, 0.2, 0.2, 0.2], B=base_B, P=0.4),
            events=[
                ObservationEvent(10.0, 15.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                 (0.7, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
            ],
            duration=400.0,
            config=SimulationConfig(architecture=ArchitectureType.B1, dt=1.0, integration_method=IntegrationMethod.RK45),
            custom_times=[0.0, 0.01, 0.05, 0.5, 2.0, 10.0, 15.0, 45.0, 120.0, 400.0],
            expected_properties="RK45 handles irregular intervals cleanly without NaN, bounds violation, or solver failure.",
        ),
        ScenarioDefinition(
            scenario_id="SC12_LONG_DURATION",
            title="10,000-step long simulation boundedness & drift check",
            classification="INVARIANT_TEST",
            initial_state=EmoState.create(E=base_E, B=base_B),
            events=[
                ObservationEvent(float(k * 500), float(k * 500 + 30), SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                 (0.6, 0.3, 0.0, 0.0, 0.0, 0.0), corroborated=True)
                for k in range(20)
            ],
            duration=10000.0,
            config=SimulationConfig(
                architecture=ArchitectureType.B1,
                dt=1.0,
                baseline=BaselineConfig(policy=BaselinePolicy.BOUNDED_ANCHOR),
                integration_method=IntegrationMethod.EXACT,
            ),
            expected_properties="10,000+ steps remain strictly finite, bounded in [0,1], with zero baseline runaway.",
        ),
    ]


def run_all_scenarios() -> list[dict]:
    results = []
    for sc in build_scenarios():
        res = run_simulation(sc.initial_state, sc.events, sc.duration, sc.config, custom_times=sc.custom_times)
        summary = compute_trajectory_summary(res.E_hist, res.B_hist, res.P_hist)

        # Evaluate explicit pass/fail for INVARIANT_TEST; EXPLORATORY stays EXPLORATORY unless invariant broken
        finite_ok = bool(
            np.all(np.isfinite(res.E_hist))
            and np.all(np.isfinite(res.B_hist))
            and np.all(np.isfinite(res.P_hist))
            and np.all((res.E_hist >= 0.0) & (res.E_hist <= 1.0))
            and np.all((res.B_hist >= 0.0) & (res.B_hist <= 1.0))
            and np.all((res.P_hist >= 0.0) & (res.P_hist <= 1.0))
        )

        status = "EXPLORATORY"
        details: dict = {}

        if not finite_ok or res.diagnostics.non_finite_events > 0 or res.diagnostics.solver_failures > 0:
            status = "FAIL"
        elif sc.scenario_id == "SC01_OPPOSING_DIRECTIONAL":
            max_conflict = float(np.max([compute_axis_conflict(e)[0] for e in res.E_hist]))
            status = "PASS" if max_conflict > 0.5 else "FAIL"
            details["max_X_conflict"] = max_conflict
        elif sc.scenario_id in ("SC02_BASELINE_UPPER_BOUNDARY", "SC03_BASELINE_LOWER_BOUNDARY"):
            exc = compute_relative_excursion(sc.initial_state.E, sc.initial_state.B, policy=sc.config.boundary_policy)
            status = "PASS" if np.all(np.isfinite(exc.R_pos)) and np.all(np.isfinite(exc.R_neg)) else "FAIL"
            details["R_pos_initial"] = [float(x) for x in exc.R_pos]
            details["R_neg_initial"] = [float(x) for x in exc.R_neg]
            details["zero_pos_headroom"] = [bool(x) for x in exc.zero_pos_headroom]
            details["zero_neg_headroom"] = [bool(x) for x in exc.zero_neg_headroom]
        elif sc.scenario_id == "SC05_PROLONGED_MODERATE":
            details["max_E_posX"] = float(np.max(res.E_hist[:, 0]))
            details["max_P"] = float(np.max(res.P_hist))
        elif sc.scenario_id == "SC07_CONTRADICTORY_ACTIVATION":
            max_conflict = float(np.max([compute_axis_conflict(e)[0] for e in res.E_hist]))
            status = "PASS" if max_conflict > 0.1 else "FAIL"
            details["max_X_conflict"] = max_conflict
        elif sc.scenario_id == "SC09_NO_INPUT_RECOVERY":
            status = "PASS" if (res.mode_hist[-1] == 0 and res.P_hist[-1, 0] < 0.20) else "FAIL"
            details["final_mode"] = int(res.mode_hist[-1])
        elif sc.scenario_id == "SC10_UNSUPPORTED_MODEL_CLAIMS":
            unchanged = np.allclose(res.E_hist, sc.initial_state.E) and np.allclose(res.P_hist, 0.0) and np.all(res.mode_hist == 0)
            status = "PASS" if unchanged else "FAIL"
            details["rejected_events"] = res.snapshots[-1].rejected_uncorroborated_count
        elif sc.scenario_id in ("SC11_IRREGULAR_INTERVALS", "SC12_LONG_DURATION"):
            status = "PASS" if finite_ok else "FAIL"

        results.append({
            "scenario_id": sc.scenario_id,
            "title": sc.title,
            "classification": sc.classification,
            "architecture": sc.config.architecture.value,
            "status": status,
            "expected_properties": sc.expected_properties,
            "wall_time_sec": res.wall_time_sec,
            "diagnostics": {
                "clip_events": res.diagnostics.clip_events,
                "non_finite_events": res.diagnostics.non_finite_events,
                "solver_failures": res.diagnostics.solver_failures,
            },
            "summary": summary,
            "details": details,
        })
    return results