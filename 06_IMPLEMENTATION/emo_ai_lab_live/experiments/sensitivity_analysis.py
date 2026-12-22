"""Global Sobol sensitivity analysis (SALib) and Fisher-Information identifiability audit."""

from __future__ import annotations

import numpy as np
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig
from emo_ai.integration import IntegrationMethod
from emo_ai.simulation import SimulationConfig, run_simulation


def _eval_trajectory_vector(theta: np.ndarray, events: list[ObservationEvent], times_sample: list[int]) -> tuple[np.ndarray, float, float]:
    lam0, kap0, a_up, a_down, th_rel, m_lam, m_kap = [float(x) for x in theta]
    init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6)
    cfg = SimulationConfig(
        architecture=ArchitectureType.B1,
        primary=PrimaryConfig(lambda_0=np.full(6, lam0), kappa_0=np.full(6, kap0)),
        escalation=EscalationConfig(
            alpha_up=a_up,
            alpha_down=a_down,
            theta_rel=np.full(6, th_rel),
            mod_lambda=np.full(6, m_lam),
            mod_kappa=np.full(6, m_kap),
        ),
        integration_method=IntegrationMethod.RK4,
        dt=1.0,
    )
    res = run_simulation(init, events, duration=120.0, cfg=cfg)
    obs = res.E_hist[times_sample, 0]
    auc_E = float(np.trapezoid(res.E_hist[:, 0], res.t_hist))
    max_P = float(np.max(res.P_hist[:, 0]))
    return obs, auc_E, max_P


def run_sensitivity_and_identifiability() -> dict:
    problem = {
        "num_vars": 7,
        "names": ["lambda_0", "kappa_0", "alpha_up", "alpha_down", "theta_rel", "mod_lambda", "mod_kappa"],
        "bounds": [
            [0.02, 0.12],
            [0.10, 0.50],
            [0.02, 0.15],
            [0.001, 0.02],
            [0.10, 0.55],
            [0.50, 4.0],
            [0.50, 3.0],
        ],
    }

    # Pulse + partial recovery + probe scenario
    events = [
        ObservationEvent(0.0, 20.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.80, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
        ObservationEvent(45.0, 60.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.55, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
    ]
    sample_idx = list(range(0, 121, 5))

    param_values = sobol_sample.sample(problem, 64, calc_second_order=False, seed=42)
    y_auc = np.zeros(param_values.shape[0], dtype=np.float64)
    y_maxP = np.zeros(param_values.shape[0], dtype=np.float64)

    for k, row in enumerate(param_values):
        _, auc_val, maxp_val = _eval_trajectory_vector(row, events, sample_idx)
        y_auc[k] = auc_val
        y_maxP[k] = maxp_val

    si_auc = sobol_analyze.analyze(problem, y_auc, calc_second_order=False, seed=42)
    si_maxP = sobol_analyze.analyze(problem, y_maxP, calc_second_order=False, seed=42)

    # Local identifiability via numerical Jacobian of observable E_+X(t) ONLY (when P(t) is latent!)
    nominal = np.array([0.05, 0.30, 0.07, 0.005, 0.30, 2.0, 1.5], dtype=np.float64)
    obs0, _, _ = _eval_trajectory_vector(nominal, events, sample_idx)
    J = np.zeros((obs0.size, nominal.size), dtype=np.float64)
    eps_rel = 1e-4
    for j in range(nominal.size):
        step = nominal[j] * eps_rel
        p_plus = nominal.copy(); p_plus[j] += step
        p_minus = nominal.copy(); p_minus[j] -= step
        obs_p, _, _ = _eval_trajectory_vector(p_plus, events, sample_idx)
        obs_m, _, _ = _eval_trajectory_vector(p_minus, events, sample_idx)
        # Log-scaled sensitivity Jacobian (column-normalized by parameter scale)
        J[:, j] = ((obs_p - obs_m) / (2.0 * step)) * nominal[j]

    # Singular values & parameter correlation matrix from (J^T J)
    _, svals, _ = np.linalg.svd(J, full_matrices=False)
    cond_number = float(svals[0] / max(svals[-1], 1e-15))
    jtj = J.T @ J
    # Regularized inverse covariance to inspect collinear pairs
    cov = np.linalg.pinv(jtj, rcond=1e-10)
    stds = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    corr = cov / np.outer(stds, stds)

    collinear_pairs = []
    names = problem["names"]
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if abs(corr[a, b]) > 0.85:
                collinear_pairs.append({
                    "param_a": names[a],
                    "param_b": names[b],
                    "correlation": float(corr[a, b]),
                })

    return {
        "n_sobol_evaluations": int(param_values.shape[0]),
        "sobol_E_auc": {
            names[i]: {"S1": float(si_auc["S1"][i]), "ST": float(si_auc["ST"][i])}
            for i in range(len(names))
        },
        "sobol_max_P": {
            names[i]: {"S1": float(si_maxP["S1"][i]), "ST": float(si_maxP["ST"][i])}
            for i in range(len(names))
        },
        "identifiability": {
            "observable": "E_+X(t) only (P latent)",
            "jacobian_singular_values": [float(s) for s in svals],
            "condition_number": cond_number,
            "collinear_pairs_abs_gt_0_85": collinear_pairs,
        },
    }