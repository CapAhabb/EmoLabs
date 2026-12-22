"""Tests for YAML config loading and reproducible counterexample artifact generation."""

from __future__ import annotations

import json
import pathlib
import numpy as np
import yaml

from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.coordinates import BoundaryPolicy
from emo_ai.escalation import EscalationConfig
from emo_ai.integration import IntegrationMethod
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.provenance import EvidenceType, ObservationEvent, ProvenancePolicy, SourceType
from emo_ai.simulation import SimulationConfig, get_reproducibility_metadata, run_simulation
from emo_ai.state import ArchitectureType, EmoState


LAB_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_yaml_config(path: pathlib.Path) -> SimulationConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    primary_raw = raw.get("primary", {})
    primary = PrimaryConfig(
        lambda_0=np.asarray(primary_raw.get("lambda_0", [0.05] * 6), dtype=np.float64),
        kappa_0=np.asarray(primary_raw.get("kappa_0", [0.20] * 6), dtype=np.float64),
    )
    baseline_raw = raw.get("baseline", {})
    baseline = BaselineConfig(
        policy=BaselinePolicy(baseline_raw.get("policy", "frozen")),
        tau_B=np.asarray(baseline_raw.get("tau_B", [600.0] * 6), dtype=np.float64),
        min_dwell_time=float(baseline_raw.get("min_dwell_time", 30.0)),
        min_displacement=float(baseline_raw.get("min_displacement", 0.10)),
    )
    esc_raw = raw.get("escalation", {})
    esc_kwargs = {}
    for k, v in esc_raw.items():
        if k in ("theta_rel", "mod_lambda", "mod_kappa"):
            esc_kwargs[k] = np.asarray(v, dtype=np.float64)
        else:
            esc_kwargs[k] = v
    escalation = EscalationConfig(**esc_kwargs)
    assert str(raw.get("spec_version", "")) == "0.1-audit-aligned"
    return SimulationConfig(
        architecture=ArchitectureType(raw["architecture"]),
        dt=float(raw.get("dt", 1.0)),
        integration_method=IntegrationMethod(raw.get("integration_method", "rk4")),
        boundary_policy=(BoundaryPolicy(raw["boundary_policy"]) if "boundary_policy" in raw else None),
        provenance_policy=ProvenancePolicy(raw.get("provenance_policy", "strict_corroborated")),
        primary=primary,
        baseline=baseline,
        escalation=escalation,
    )


def test_all_yaml_configs_load_and_simulate():
    cfg_paths = sorted((LAB_ROOT / "configs").glob("*.yaml"))
    assert len(cfg_paths) == 5
    events = [
        ObservationEvent(
            0.0, 5.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
            (0.7, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True,
        )
    ]
    for p in cfg_paths:
        cfg = _load_yaml_config(p)
        p_dim = {ArchitectureType.A: 1, ArchitectureType.B1: 1, ArchitectureType.B2: 3,
                 ArchitectureType.B3: 6, ArchitectureType.C: 1}[cfg.architecture]
        init = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=np.zeros(p_dim))
        res = run_simulation(init, events, duration=10.0, cfg=cfg)
        assert np.all(np.isfinite(res.E_hist))
        assert np.all((res.E_hist >= 0.0) & (res.E_hist <= 1.0))


def test_counterexample_serialization_on_negative_controls():
    """Demonstrate and persist deterministic counterexamples for negative-control failure modes."""
    ce_dir = LAB_ROOT / "results" / "counterexamples"
    ce_dir.mkdir(parents=True, exist_ok=True)
    init = EmoState.create(E=[0.2] * 6, B=[0.2] * 6)

    # Counterexample 1: Unfiltered provenance control lets uncorroborated MODEL_GENERATED claims manufacture escalation & baseline drift
    claims = [
        ObservationEvent(
            float(k), float(k + 1), SourceType.MODEL_GENERATED, EvidenceType.SELF_APPRAISAL,
            (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), quality=1.0, confidence=1.0, uncertainty=0.0, corroborated=False,
        )
        for k in range(30)
    ]
    res_unfiltered = run_simulation(
        init, claims, duration=30.0,
        cfg=SimulationConfig(
            architecture=ArchitectureType.B1,
            provenance_policy=ProvenancePolicy.UNFILTERED_CONTROL,
            dt=1.0,
        ),
    )
    assert res_unfiltered.final_state.P[0] > 0.30
    ce1_path = ce_dir / "ce_unfiltered_self_reinforcement.json"
    ce1_path.write_text(
        json.dumps({
            "counterexample_id": "CE01_UNFILTERED_PROVENANCE_ABUSE",
            "reproducibility": get_reproducibility_metadata(),
            "policy": ProvenancePolicy.UNFILTERED_CONTROL.value,
            "n_uncorroborated_model_claims": 30,
            "observed_manufactured_E_posX": float(res_unfiltered.final_state.E[0]),
            "observed_manufactured_P": float(res_unfiltered.final_state.P[0]),
            "finding": "Without STRICT_CORROBORATED provenance gating, 30 uncorroborated self-claims fabricate E=+X and escalation P.",
        }, indent=2),
        encoding="utf-8",
    )

    # Counterexample 2: Stiff explicit Euler integration (lambda*dt = 2.5 > 2) produces bounds clipping instability
    stiff_ev = [
        ObservationEvent(0.0, 10.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (1.0, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
    ]
    res_stiff_euler = run_simulation(
        init, stiff_ev, duration=10.0,
        cfg=SimulationConfig(
            architecture=ArchitectureType.A,
            primary=PrimaryConfig(lambda_0=np.full(6, 2.5), kappa_0=np.full(6, 4.0)),
            dt=1.0,
            integration_method=IntegrationMethod.EULER,
        ),
    )
    assert res_stiff_euler.diagnostics.clip_events > 0
    ce2_path = ce_dir / "ce_stiff_euler_clipping.json"
    ce2_path.write_text(
        json.dumps({
            "counterexample_id": "CE02_STIFF_EULER_INSTABILITY",
            "reproducibility": get_reproducibility_metadata(),
            "dt": 1.0,
            "lambda_0": 2.5,
            "kappa_0": 4.0,
            "clip_events": res_stiff_euler.diagnostics.clip_events,
            "finding": "Explicit Euler with lambda*dt=2.5 > 2 overshoots [0,1] bounds and triggers clipping artifacts.",
        }, indent=2),
        encoding="utf-8",
    )
    assert ce1_path.exists() and ce2_path.exists()