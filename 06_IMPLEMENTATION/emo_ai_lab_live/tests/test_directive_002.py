"""Directive 002 regression and Hypothesis property-based tests."""

import numpy as np
from hypothesis import given, settings, strategies as st

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.baselines import BaselineConfig, BaselinePolicy, compute_baseline_derivative
from emo_ai.coordinates import BoundaryPolicy, compute_axis_conflict
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig, ModulationLaw, compute_modulated_primary_params
from emo_ai.integration import IntegrationMethod
from emo_ai.simulation import SimulationConfig, run_simulation
from experiments.excitation_protocols import build_excitation_library
from experiments.identifiability_analysis import (
    BOUNDS_ORIG,
    NOMINAL_ORIG,
    _analyze_jacobian,
    _protocol_jacobian,
    _recover_parameters,
    PARAM_NAMES_ORIG,
)


def _stabilized_hill_cfg() -> EscalationConfig:
    return EscalationConfig(
        modulation_law=ModulationLaw.BOUNDED_HILL,
        delta_lambda_max=np.full(6, 0.55),
        delta_kappa_max=np.full(6, 0.45),
        k_sat_lambda=0.35,
        k_sat_kappa=0.20,
    )


def test_bounded_modulation_laws_stay_positive_and_capped():
    primary = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.20))
    B = np.full(6, 0.20)
    P_vals = [0.0, 0.1, 0.5, 1.0]

    for law in (ModulationLaw.ORIGINAL, ModulationLaw.MICHAELIS_MENTEN, ModulationLaw.EXP_SATURATING, ModulationLaw.BOUNDED_HILL):
        esc = EscalationConfig(
            modulation_law=law,
            delta_lambda_max=np.full(6, 0.55),
            delta_kappa_max=np.full(6, 0.45),
            k_sat_lambda=0.35,
            k_sat_kappa=0.20,
        )
        lam_prev = float("inf")
        kap_prev = 0.0
        for pv in P_vals:
            lam, kap, _, _ = compute_modulated_primary_params(primary, B, np.array([pv]), ArchitectureType.B1, 0, esc)
            assert np.all(lam > 0.0)
            assert np.all(kap >= primary.kappa_0)
            assert float(lam[0]) <= lam_prev + 1e-15
            assert float(kap[0]) >= kap_prev - 1e-15
            lam_prev = float(lam[0])
            kap_prev = float(kap[0])

        if law == ModulationLaw.BOUNDED_HILL:
            lam1, kap1, _, _ = compute_modulated_primary_params(primary, B, np.array([1.0]), ArchitectureType.B1, 0, esc)
            assert np.all(lam1 >= primary.lambda_0 * (1.0 - esc.delta_lambda_max) - 1e-15)
            assert np.all(kap1 <= primary.kappa_0 * (1.0 + esc.delta_kappa_max) + 1e-15)


def test_no_runaway_moderate_saturation_under_bounded_hill():
    init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6)
    ev = [ObservationEvent(0.0, 300.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                           (0.28, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
    primary = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.20))

    res_orig = run_simulation(
        init, ev, duration=300.0,
        cfg=SimulationConfig(architecture=ArchitectureType.B1, primary=primary,
                             baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
                             escalation=EscalationConfig(modulation_law=ModulationLaw.ORIGINAL), dt=1.0),
    )
    res_hill = run_simulation(
        init, ev, duration=300.0,
        cfg=SimulationConfig(architecture=ArchitectureType.B1, primary=primary,
                             baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
                             escalation=_stabilized_hill_cfg(), dt=1.0),
    )
    assert float(np.max(res_orig.E_hist[:, 0])) > 0.90
    assert float(np.max(res_hill.E_hist[:, 0])) < 0.78
    assert res_hill.diagnostics.clip_events == 0


def test_post_input_recovery_and_escalation_dependent_decay():
    ev_pulse = [ObservationEvent(0.0, 40.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                 (0.60, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
    cfg = SimulationConfig(
        architecture=ArchitectureType.B1,
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
        escalation=_stabilized_hill_cfg(),
        dt=1.0,
    )
    res_rec = run_simulation(EmoState.create(E=[0.20] * 6, B=[0.20] * 6), ev_pulse, duration=400.0, cfg=cfg)
    assert np.all(np.diff(res_rec.E_hist[40:, 0]) <= 1e-12)
    assert np.all(np.diff(res_rec.P_hist[40:, 0]) <= 1e-12)
    assert abs(float(res_rec.final_state.E[0]) - 0.20) < 0.02
    assert float(res_rec.final_state.P[0]) < 0.12

    # Same (E, B) at t=0, different P(0): higher P(0) decays slower
    s_lowP = EmoState.create(E=[0.80, 0.20, 0.20, 0.20, 0.20, 0.20], B=[0.20] * 6, P=0.0)
    s_highP = EmoState.create(E=[0.80, 0.20, 0.20, 0.20, 0.20, 0.20], B=[0.20] * 6, P=0.80)
    r_low = run_simulation(s_lowP, [], duration=30.0, cfg=cfg)
    r_high = run_simulation(s_highP, [], duration=30.0, cfg=cfg)
    assert float(r_high.final_state.E[0]) > float(r_low.final_state.E[0]) + 0.10


def test_baseline_independence_from_escalation_and_opposing_direction_preservation():
    E = np.array([0.85, 0.75, 0.20, 0.20, 0.20, 0.20], dtype=np.float64)
    B = np.full(6, 0.20, dtype=np.float64)
    base_cfg = BaselineConfig(policy=BaselinePolicy.GATED_SLOW_EMA, min_dwell_time=10.0, min_displacement=0.10)
    dB_1 = compute_baseline_derivative(E, B, permitted_for_baseline=True, baseline_dwell_time=20.0, cfg=base_cfg)
    dB_2 = compute_baseline_derivative(E, B, permitted_for_baseline=True, baseline_dwell_time=20.0, cfg=base_cfg)
    assert np.array_equal(dB_1, dB_2)  # compute_baseline_derivative takes no P argument

    # Co-activated opposing directions +X and -X do not cancel under stabilized escalation
    ev_both = [ObservationEvent(0.0, 30.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                (0.85, 0.75, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
    cfg = SimulationConfig(architecture=ArchitectureType.B1, escalation=_stabilized_hill_cfg(), dt=1.0)
    res = run_simulation(EmoState.create(E=[0.20] * 6, B=[0.20] * 6), ev_both, duration=30.0, cfg=cfg)
    assert float(res.final_state.E[0]) > 0.70 and float(res.final_state.E[1]) > 0.65
    conflict = compute_axis_conflict(res.final_state.E)
    assert float(conflict[0]) > 0.60


def test_provenance_rejection_and_numerical_convergence_under_stabilized_law():
    uncorr = [ObservationEvent(0.0, 30.0, SourceType.MODEL_GENERATED, EvidenceType.SELF_APPRAISAL,
                               (1.0, 0.9, 0.8, 0.0, 0.0, 0.0), corroborated=False)]
    cfg_1 = SimulationConfig(architecture=ArchitectureType.B1, escalation=_stabilized_hill_cfg(), dt=1.0)
    res_uncorr = run_simulation(EmoState.create(E=[0.20] * 6, B=[0.20] * 6), uncorr, duration=30.0, cfg=cfg_1)
    assert np.allclose(res_uncorr.E_hist, 0.20)
    assert np.allclose(res_uncorr.P_hist, 0.0)

    ev = [ObservationEvent(0.0, 40.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                           (0.80, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
    cfg_fine = SimulationConfig(architecture=ArchitectureType.B1, escalation=_stabilized_hill_cfg(), dt=0.25)
    r_coarse = run_simulation(EmoState.create(E=[0.20] * 6, B=[0.20] * 6), ev, duration=80.0, cfg=cfg_1)
    r_fine = run_simulation(EmoState.create(E=[0.20] * 6, B=[0.20] * 6), ev, duration=80.0, cfg=cfg_fine)
    assert abs(float(r_coarse.final_state.E[0]) - float(r_fine.final_state.E[0])) < 1e-3
    assert abs(float(r_coarse.final_state.P[0]) - float(r_fine.final_state.P[0])) < 1e-4

    # Pure smooth RK4 convergence with frozen baseline is < 1e-6
    cfg_f1 = SimulationConfig(architecture=ArchitectureType.B1, baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
                              escalation=_stabilized_hill_cfg(), dt=1.0)
    cfg_f2 = SimulationConfig(architecture=ArchitectureType.B1, baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
                              escalation=_stabilized_hill_cfg(), dt=0.25)
    rf1 = run_simulation(EmoState.create(E=[0.20] * 6, B=[0.20] * 6), ev, duration=80.0, cfg=cfg_f1)
    rf2 = run_simulation(EmoState.create(E=[0.20] * 6, B=[0.20] * 6), ev, duration=80.0, cfg=cfg_f2)
    assert abs(float(rf1.final_state.E[0]) - float(rf2.final_state.E[0])) < 1e-6


def test_protocol_reproducibility_and_opt4_recovery():
    lib1 = build_excitation_library()
    lib2 = build_excitation_library()
    assert [p.protocol_id for p in lib1] == [p.protocol_id for p in lib2]
    assert len(lib1) == 7

    proto_map = {p.protocol_id: p for p in lib1}
    opt4_ids = ["P1_BRIEF_HIGH", "P4_VARIABLE_AMPLITUDE", "P5_ESCALATION_RECOVERY", "P6_INITIAL_P_VARIATION"]
    opt4 = [proto_map[pid] for pid in opt4_ids]

    J_opt4 = np.vstack([_protocol_jacobian(p, NOMINAL_ORIG, ModulationLaw.ORIGINAL) for p in opt4])
    metrics = _analyze_jacobian(J_opt4, PARAM_NAMES_ORIG)
    assert metrics["rank"] == 7
    assert metrics["condition_number"] < 60.0
    assert metrics["n_collinear_gt_0_85"] <= 1

    rec = _recover_parameters(opt4, NOMINAL_ORIG, BOUNDS_ORIG, ModulationLaw.ORIGINAL, noise_sigma=0.01, seeds=(101,))
    assert rec["mean_param_rel_error"] < 0.08
    assert rec["mean_clean_trajectory_rmse"] < 0.005


@settings(max_examples=25, deadline=None)
@given(
    law=st.sampled_from(list(ModulationLaw)),
    u_val=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    d_lam=st.floats(min_value=0.0, max_value=0.9, allow_nan=False),
    d_kap=st.floats(min_value=0.0, max_value=2.0, allow_nan=False),
    k_sat=st.floats(min_value=0.05, max_value=1.0, allow_nan=False),
)
def test_hypothesis_bounded_stabilized_modulation_invariants(law, u_val, d_lam, d_kap, k_sat):
    esc = EscalationConfig(
        modulation_law=law,
        delta_lambda_max=np.full(6, d_lam),
        delta_kappa_max=np.full(6, d_kap),
        k_sat_lambda=k_sat,
        k_sat_kappa=k_sat,
    )
    cfg = SimulationConfig(architecture=ArchitectureType.B1, escalation=esc, dt=1.0)
    ev = [ObservationEvent(0.0, 20.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                           (u_val, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
    init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6)
    res1 = run_simulation(init, ev, duration=40.0, cfg=cfg)
    res2 = run_simulation(init, ev, duration=40.0, cfg=cfg)
    assert np.all(np.isfinite(res1.E_hist)) and np.all((res1.E_hist >= 0.0) & (res1.E_hist <= 1.0))
    assert np.all(np.isfinite(res1.P_hist)) and np.all((res1.P_hist >= 0.0) & (res1.P_hist <= 1.0))
    assert np.array_equal(res1.E_hist, res2.E_hist)
    assert np.array_equal(res1.P_hist, res2.P_hist)