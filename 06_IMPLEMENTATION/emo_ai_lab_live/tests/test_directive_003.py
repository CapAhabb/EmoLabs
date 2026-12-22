"""Directive 003 regression, invariant, and identifiability-hierarchy tests."""

import pathlib
import numpy as np
import pytest
import yaml

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig, ModulationLaw, compute_modulated_primary_params
from emo_ai.simulation import SimulationConfig, run_simulation
from experiments.excitation_protocols import ExcitationProtocol, build_excitation_library
from experiments.identifiability_analysis import (
    BOUNDS_ORIG,
    BOUNDS_STAB,
    NOMINAL_ORIG,
    NOMINAL_STAB,
    PARAM_NAMES_ORIG,
    PARAM_NAMES_STAB,
    _analyze_jacobian,
    _protocol_jacobian,
)
from experiments.d003_exp_a_initial_conditions import _joint_jacobian, _run_case
from experiments.d003_exp_b_stability_surface import _steady_state
from experiments.d003_exp_c_protocol_opt import _jac, _recover_suite, build_extended_zero_oracle_library


def test_hill_n_validation_and_default_compatibility():
    with pytest.raises(ValueError, match="hill_n"):
        EscalationConfig(modulation_law=ModulationLaw.BOUNDED_HILL, hill_n=0.5)

    primary = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.20))
    B = np.full(6, 0.20)
    esc1 = EscalationConfig(modulation_law=ModulationLaw.BOUNDED_HILL, hill_n=1.0, k_sat_lambda=0.45, k_sat_kappa=0.45)
    esc2 = EscalationConfig(modulation_law=ModulationLaw.BOUNDED_HILL, hill_n=2.0, k_sat_lambda=0.45, k_sat_kappa=0.45)

    # At P=0 and P=K, n=1 and n=2 must match identically; at P < K, n=2 is attenuated; at P > K, n=2 is steeper
    l0_1, k0_1, _, _ = compute_modulated_primary_params(primary, B, np.array([0.0]), ArchitectureType.B1, 0, esc1)
    l0_2, k0_2, _, _ = compute_modulated_primary_params(primary, B, np.array([0.0]), ArchitectureType.B1, 0, esc2)
    assert np.allclose(l0_1, primary.lambda_0) and np.allclose(l0_2, primary.lambda_0)
    assert np.allclose(k0_1, primary.kappa_0) and np.allclose(k0_2, primary.kappa_0)

    lk_1, kk_1, _, _ = compute_modulated_primary_params(primary, B, np.array([0.45]), ArchitectureType.B1, 0, esc1)
    lk_2, kk_2, _, _ = compute_modulated_primary_params(primary, B, np.array([0.45]), ArchitectureType.B1, 0, esc2)
    assert np.allclose(lk_1, lk_2) and np.allclose(kk_1, kk_2)

    ll_1, kl_1, _, _ = compute_modulated_primary_params(primary, B, np.array([0.15]), ArchitectureType.B1, 0, esc1)
    ll_2, kl_2, _, _ = compute_modulated_primary_params(primary, B, np.array([0.15]), ArchitectureType.B1, 0, esc2)
    assert float(ll_2[0]) > float(ll_1[0]) and float(kl_2[0]) < float(kl_1[0])

    # Default ModulationLaw.ORIGINAL ignores hill_n and remains unchanged
    esc_orig = EscalationConfig(modulation_law=ModulationLaw.ORIGINAL)
    lo, ko, _, _ = compute_modulated_primary_params(primary, B, np.array([0.65]), ArchitectureType.B1, 0, esc_orig)
    assert np.isclose(float(lo[0]), 0.05 / (1.0 + 2.0 * 0.65))
    assert np.isclose(float(ko[0]), 0.20 * (1.0 + 1.5 * 0.65))


def test_experiment_b_pareto_operating_region_and_initial_p_stability():
    primary = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.20))
    esc_pareto = EscalationConfig(
        modulation_law=ModulationLaw.BOUNDED_HILL,
        delta_lambda_max=np.full(6, 0.55),
        delta_kappa_max=np.full(6, 0.45),
        k_sat_lambda=0.45,
        k_sat_kappa=0.45,
        hill_n=2.0,
    )
    e028, _, _ = _steady_state(0.28, primary, esc_pareto)
    e010, _, _ = _steady_state(0.10, primary, esc_pareto)
    E_A_010 = (0.05 * 0.20 + 0.20 * 0.10) / (0.05 + 0.20 * 0.10)
    assert e028 <= 0.82
    assert (e010 - E_A_010) <= 0.18

    # Initial P(0) divergence at u=0.08 is strictly smaller under BOUNDED_HILL_n2_K45 than ORIGINAL, with 0 clips
    ev = [ObservationEvent(0.0, 250.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                           (0.08, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
    finals_orig, finals_hill = [], []
    for esc, out in [(EscalationConfig(modulation_law=ModulationLaw.ORIGINAL), finals_orig), (esc_pareto, finals_hill)]:
        cfg = SimulationConfig(
            architecture=ArchitectureType.B1, primary=primary,
            baseline=BaselineConfig(policy=BaselinePolicy.FROZEN), escalation=esc, dt=1.0,
        )
        for p0 in (0.0, 0.90):
            res = run_simulation(EmoState.create(E=[0.20] * 6, B=[0.20] * 6, P=p0), ev, duration=250.0, cfg=cfg)
            assert res.diagnostics.clip_events == 0
            out.append(float(res.final_state.E[0]))
    assert abs(finals_hill[1] - finals_hill[0]) < abs(finals_orig[1] - finals_orig[0]) * 0.5


def test_experiment_a_misspecified_p6_fails_and_joint_degrades_conditioning():
    lib = build_excitation_library()
    pmap = {p.protocol_id: p for p in lib}
    opt4 = [pmap["P1_BRIEF_HIGH"], pmap["P4_VARIABLE_AMPLITUDE"], pmap["P5_ESCALATION_RECOVERY"], pmap["P6_INITIAL_P_VARIATION"]]

    # Falsely assuming P6(0)=0 when true P6(0)=0.65 causes severe failure
    misspec = _run_case(
        "A2_check", opt4, NOMINAL_ORIG, BOUNDS_ORIG, PARAM_NAMES_ORIG, ModulationLaw.ORIGINAL,
        true_p_list=[[0.0, 0.0, 0.0, 0.65]],
        fixed_p_prior_list=[[0.0, 0.0, 0.0, 0.0]],
        joint_indices=[],
        seeds=(101,),
    )
    assert misspec["convergence_failures"] == 1
    assert misspec["worst_theta_param_rel_error"] > 1.0

    # Joint 8D estimation degrades cond(J) vs known 7D, and 11D all-unknown-P0 degrades > 10x
    J7 = np.vstack([_protocol_jacobian(p, NOMINAL_ORIG, ModulationLaw.ORIGINAL) for p in opt4])
    J8 = _joint_jacobian(opt4, NOMINAL_ORIG, [0.0, 0.0, 0.0, 0.65], [3], ModulationLaw.ORIGINAL)
    J11 = _joint_jacobian(opt4, NOMINAL_ORIG, [0.15, 0.35, 0.10, 0.70], [0, 1, 2, 3], ModulationLaw.ORIGINAL)
    c7 = _analyze_jacobian(J7, PARAM_NAMES_ORIG)["condition_number"]
    c8 = _analyze_jacobian(J8, [*PARAM_NAMES_ORIG, "P0_P6"])["condition_number"]
    c11 = _analyze_jacobian(J11, [*PARAM_NAMES_ORIG, "P0_P1", "P0_P4", "P0_P5", "P0_P6"])["condition_number"]
    assert c8 > c7 * 2.0
    assert c11 > c7 * 15.0


def test_experiment_c_zero_oracle_suite_replaces_p6_cleanly():
    zlib = build_extended_zero_oracle_library()
    assert all(float(p.initial_state.P[0]) == 0.0 for p in zlib)
    zmap = {p.protocol_id: p for p in zlib}
    z_eopt4 = [zmap["P2_SUSTAINED_MODERATE"], zmap["P4_VARIABLE_AMPLITUDE"], zmap["P8_PRIMED_PROBE"], zmap["P10_DESCENDING_STAIRCASE"]]

    J = np.vstack([_jac(p, NOMINAL_STAB, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0) for p in z_eopt4])
    metrics = _analyze_jacobian(J, PARAM_NAMES_STAB)
    assert metrics["rank"] == 7
    assert metrics["condition_number"] < 65.0
    assert metrics["n_collinear_gt_0_85"] == 0

    rec = _recover_suite(z_eopt4, NOMINAL_STAB, BOUNDS_STAB, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0, 0.010, (101,))
    assert rec["mean_param_rel_error"] < 0.07
    assert rec["mean_clean_traj_rmse"] < 0.003


def test_experiment_d_subthreshold_structural_rank_deficiency_vs_full_local_rank():
    sub_thresh = ExcitationProtocol(
        protocol_id="SUB_THRESH",
        name="Sub-threshold step",
        purpose="Structural rank check when R+ < theta_rel everywhere",
        initial_state=EmoState.create(E=[0.20] * 6, B=[0.20] * 6, P=0.0),
        events=[ObservationEvent(0.0, 60.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                 (0.06, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)],
        duration=100.0,
        sample_times=[float(t) for t in range(0, 101, 4)],
    )
    J_sub = _jac(sub_thresh, NOMINAL_STAB, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0)
    m_sub = _analyze_jacobian(J_sub, PARAM_NAMES_STAB)
    assert m_sub["rank"] == 6
    assert m_sub["sigma_min"] < 1e-12
    assert abs(m_sub["weakest_singular_vector"]["theta_rel"]) > 0.99

    zlib = build_extended_zero_oracle_library()
    zmap = {p.protocol_id: p for p in zlib}
    z_eopt4 = [zmap["P2_SUSTAINED_MODERATE"], zmap["P4_VARIABLE_AMPLITUDE"], zmap["P8_PRIMED_PROBE"], zmap["P10_DESCENDING_STAIRCASE"]]
    for th in [
        np.array([0.05, 0.30, 0.07, 0.005, 0.30, 0.55, 0.45]),
        np.array([0.04, 0.40, 0.14, 0.002, 0.20, 0.70, 0.65]),
        np.array([0.12, 0.50, 0.08, 0.006, 0.30, 0.55, 0.45]),
    ]:
        Jf = np.vstack([_jac(p, th, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0) for p in z_eopt4])
        assert _analyze_jacobian(Jf, PARAM_NAMES_STAB)["rank"] == 7


def test_directive_003_yaml_config_parses():
    cfg_path = pathlib.Path(__file__).resolve().parent.parent / "configs" / "experiments" / "directive_003.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert raw["architecture"] == "B1"
    assert raw["pareto_recommended_bounded_hill"]["hill_n"] == 2.0
    assert raw["pareto_recommended_bounded_hill"]["k_sat_lambda"] == 0.45
    assert len(raw["experiment_c"]["candidate_zero_oracle_protocols"]) == 10