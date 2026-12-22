"""Directive 002 — Investigations B, C, and D: Identifiability, Optimal Design, and 2x2 Study."""

from __future__ import annotations

import itertools
import json
import pathlib
import time
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig, ModulationLaw
from emo_ai.integration import IntegrationMethod
from emo_ai.simulation import SimulationConfig, run_simulation
from experiments.excitation_protocols import ExcitationProtocol, build_excitation_library


PARAM_NAMES_ORIG = ["lambda_0", "kappa_0", "alpha_up", "alpha_down", "theta_rel", "mod_lambda", "mod_kappa"]
PARAM_NAMES_STAB = ["lambda_0", "kappa_0", "alpha_up", "alpha_down", "theta_rel", "delta_lambda_max", "delta_kappa_max"]
PARAM_NAMES_STAB_WITH_K = [*PARAM_NAMES_STAB, "k_sat_lambda", "k_sat_kappa"]

NOMINAL_ORIG = np.array([0.05, 0.30, 0.07, 0.005, 0.30, 2.0, 1.5], dtype=np.float64)
BOUNDS_ORIG = (
    np.array([0.005, 0.05, 0.005, 0.0005, 0.05, 0.05, 0.05], dtype=np.float64),
    np.array([0.25, 1.00, 0.30, 0.05, 0.70, 6.0, 5.0], dtype=np.float64),
)

NOMINAL_STAB = np.array([0.05, 0.30, 0.07, 0.005, 0.30, 0.55, 0.45], dtype=np.float64)
BOUNDS_STAB = (
    np.array([0.005, 0.05, 0.005, 0.0005, 0.05, 0.02, 0.02], dtype=np.float64),
    np.array([0.25, 1.00, 0.30, 0.05, 0.70, 0.90, 2.00], dtype=np.float64),
)
NOMINAL_STAB_WITH_K = np.array([0.05, 0.30, 0.07, 0.005, 0.30, 0.55, 0.45, 0.35, 0.20], dtype=np.float64)


def _baseline_single_protocol() -> ExcitationProtocol:
    """Exact Directive 001 single-protocol benchmark from sensitivity_analysis.py."""
    return ExcitationProtocol(
        protocol_id="P0_BASELINE_SINGLE",
        name="Original 2-pulse benchmark",
        purpose="Baseline reference from sensitivity_analysis.py (cond=837.53).",
        initial_state=EmoState.create(E=[0.20] * 6, B=[0.20] * 6, P=0.0),
        events=[
            ObservationEvent(0.0, 20.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                             (0.80, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
            ObservationEvent(45.0, 60.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                             (0.55, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
        ],
        duration=120.0,
        sample_times=[float(t) for t in range(0, 121, 5)],
    )


def _make_cfg(theta: np.ndarray, law: ModulationLaw, dt: float = 1.0) -> SimulationConfig:
    lam0, kap0, a_up, a_dn, th_rel, p5, p6 = [float(x) for x in theta[:7]]
    if law == ModulationLaw.ORIGINAL:
        esc = EscalationConfig(
            alpha_up=a_up, alpha_down=a_dn, theta_rel=np.full(6, th_rel),
            mod_lambda=np.full(6, p5), mod_kappa=np.full(6, p6),
            modulation_law=ModulationLaw.ORIGINAL,
        )
    elif law == ModulationLaw.BOUNDED_HILL:
        k_lam = float(theta[7]) if theta.size >= 9 else 0.35
        k_kap = float(theta[8]) if theta.size >= 9 else 0.20
        esc = EscalationConfig(
            alpha_up=a_up, alpha_down=a_dn, theta_rel=np.full(6, th_rel),
            delta_lambda_max=np.full(6, p5), delta_kappa_max=np.full(6, p6),
            k_sat_lambda=k_lam, k_sat_kappa=k_kap,
            modulation_law=ModulationLaw.BOUNDED_HILL,
        )
    else:
        raise ValueError(f"Unsupported law {law}")

    return SimulationConfig(
        architecture=ArchitectureType.B1,
        primary=PrimaryConfig(lambda_0=np.full(6, lam0), kappa_0=np.full(6, kap0)),
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
        escalation=esc,
        integration_method=IntegrationMethod.RK4,
        dt=dt,
    )


def _simulate_protocol(
    proto: ExcitationProtocol,
    theta: np.ndarray,
    law: ModulationLaw,
    dt: float = 1.0,
    observe_P: bool = False,
) -> np.ndarray:
    cfg = _make_cfg(theta, law, dt=dt)
    custom = proto.sample_times if proto.protocol_id == "P7_IRREGULAR_TIMING" else None
    res = run_simulation(proto.initial_state, proto.events, duration=proto.duration, cfg=cfg, custom_times=custom)
    idx = [int(np.argmin(np.abs(res.t_hist - t))) for t in proto.sample_times]
    if observe_P:
        return np.concatenate([res.E_hist[idx, 0], res.P_hist[idx, 0]])
    return res.E_hist[idx, 0]


def _protocol_jacobian(
    proto: ExcitationProtocol,
    theta: np.ndarray,
    law: ModulationLaw,
    eps_rel: float = 1e-4,
    dt: float = 1.0,
    observe_P: bool = False,
) -> np.ndarray:
    obs0 = _simulate_protocol(proto, theta, law, dt=dt, observe_P=observe_P)
    J = np.zeros((obs0.size, theta.size), dtype=np.float64)
    for j in range(theta.size):
        step = theta[j] * eps_rel
        tp = theta.copy(); tp[j] += step
        tm = theta.copy(); tm[j] -= step
        op = _simulate_protocol(proto, tp, law, dt=dt, observe_P=observe_P)
        om = _simulate_protocol(proto, tm, law, dt=dt, observe_P=observe_P)
        J[:, j] = ((op - om) / (2.0 * step)) * theta[j]  # log-parameter sensitivity: dY / d(log theta)
    return J


def _analyze_jacobian(J: np.ndarray, param_names: list[str], noise_sigma: float = 0.01) -> dict:
    _, svals, Vt = np.linalg.svd(J, full_matrices=False)
    rank = int(np.sum(svals > 1e-10 * svals[0])) if svals[0] > 0 else 0
    s_min = float(svals[-1])
    cond = float(svals[0] / max(s_min, 1e-15))
    jtj = J.T @ J
    sign, logdet = np.linalg.slogdet(jtj + 1e-18 * np.eye(J.shape[1]))
    d_opt = float(logdet) if sign > 0 else float("-inf")
    cov_norm = np.linalg.pinv(jtj, rcond=1e-12)
    a_opt = float(np.trace(cov_norm))
    stds = np.sqrt(np.maximum(np.diag(cov_norm), 1e-18))
    corr = cov_norm / np.outer(stds, stds)

    max_corr = 0.0
    collinear = []
    for a in range(len(param_names)):
        for b in range(a + 1, len(param_names)):
            cval = float(corr[a, b])
            if abs(cval) > max_corr:
                max_corr = abs(cval)
            if abs(cval) > 0.85:
                collinear.append({"param_a": param_names[a], "param_b": param_names[b], "correlation": cval})

    rel_ci95 = {param_names[i]: float(1.96 * noise_sigma * stds[i]) for i in range(len(param_names))}

    return {
        "n_obs": int(J.shape[0]),
        "rank": rank,
        "singular_values": [float(s) for s in svals],
        "sigma_min": s_min,
        "e_opt_sigma_min": s_min,
        "condition_number": cond,
        "d_opt_logdet": d_opt,
        "a_opt_trace_inv": a_opt,
        "max_abs_correlation": float(max_corr),
        "n_collinear_gt_0_85": len(collinear),
        "collinear_pairs": collinear,
        "relative_95pct_ci_halfwidth_sigma0_01": rel_ci95,
        "weakest_singular_vector": {param_names[k]: float(Vt[-1, k]) for k in range(len(param_names))},
    }


def _search_optimal_subsets(
    jac_map: dict[str, np.ndarray],
    lib_ids: list[str],
    param_names: list[str],
) -> dict[str, dict]:
    by_size: dict[str, dict] = {}
    for size in range(1, len(lib_ids) + 1):
        best_d = None
        best_a = None
        best_e = None
        for comb in itertools.combinations(lib_ids, size):
            J = np.vstack([jac_map[cid] for cid in comb])
            a = _analyze_jacobian(J, param_names)
            if best_d is None or a["d_opt_logdet"] > best_d["metrics"]["d_opt_logdet"]:
                best_d = {"protocols": list(comb), "metrics": a}
            if best_a is None or a["a_opt_trace_inv"] < best_a["metrics"]["a_opt_trace_inv"]:
                best_a = {"protocols": list(comb), "metrics": a}
            if best_e is None or a["e_opt_sigma_min"] > best_e["metrics"]["e_opt_sigma_min"]:
                best_e = {"protocols": list(comb), "metrics": a}
        by_size[str(size)] = {
            "d_optimal": best_d,
            "a_optimal": best_a,
            "e_optimal": best_e,
        }
    return by_size


def _recover_parameters(
    protocols: list[ExcitationProtocol],
    true_theta: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    law: ModulationLaw,
    noise_sigma: float,
    seeds: tuple[int, ...],
) -> dict:
    clean_obs = [_simulate_protocol(p, true_theta, law) for p in protocols]
    lb, ub = bounds
    rel_errors = []
    traj_rmses = []
    max_rel_errs = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        noisy_obs = [np.clip(y + rng.normal(0.0, noise_sigma, size=y.shape), 0.0, 1.0) for y in clean_obs]
        pert = rng.uniform(0.70, 1.30, size=true_theta.size)
        x0 = np.clip(true_theta * pert, lb * 1.02, ub * 0.98)

        def res_fn(x: np.ndarray) -> np.ndarray:
            return np.concatenate([_simulate_protocol(pr, x, law) - y_obs for pr, y_obs in zip(protocols, noisy_obs)])

        opt = least_squares(res_fn, x0, bounds=(lb, ub), max_nfev=15, xtol=1e-3, ftol=1e-3)
        rel_err = np.abs(opt.x - true_theta) / true_theta
        rel_errors.append(rel_err)
        max_rel_errs.append(float(np.max(rel_err)))
        clean_pred = np.concatenate([_simulate_protocol(pr, opt.x, law) for pr in protocols])
        clean_ref = np.concatenate(clean_obs)
        traj_rmses.append(float(np.sqrt(np.mean((clean_pred - clean_ref) ** 2))))

    mean_rel_per_param = np.mean(np.vstack(rel_errors), axis=0)
    return {
        "noise_sigma": noise_sigma,
        "n_trials": len(seeds),
        "mean_param_rel_error": float(np.mean(mean_rel_per_param)),
        "worst_trial_max_param_rel_error": float(np.max(max_rel_errs)),
        "mean_clean_trajectory_rmse": float(np.mean(traj_rmses)),
        "per_param_mean_rel_error": [float(x) for x in mean_rel_per_param],
    }


def run_identifiability_and_2x2_study(plot_path: pathlib.Path | None = None) -> dict:
    t0 = time.perf_counter()
    p0 = _baseline_single_protocol()
    lib = build_excitation_library()
    all_protos = [p0, *lib]
    lib_ids = [p.protocol_id for p in lib]
    proto_map = {p.protocol_id: p for p in lib}

    # 1. Single-protocol Jacobians (ORIGINAL and BOUNDED_HILL)
    jac_orig = {p.protocol_id: _protocol_jacobian(p, NOMINAL_ORIG, ModulationLaw.ORIGINAL) for p in all_protos}
    jac_stab = {p.protocol_id: _protocol_jacobian(p, NOMINAL_STAB, ModulationLaw.BOUNDED_HILL) for p in all_protos}

    single_protocol_orig = {pid: _analyze_jacobian(J, PARAM_NAMES_ORIG) for pid, J in jac_orig.items()}
    single_protocol_stab = {pid: _analyze_jacobian(J, PARAM_NAMES_STAB) for pid, J in jac_stab.items()}

    # 2. Exact 127-subset search for D-, A-, and E-optimality
    subsets_orig = _search_optimal_subsets(jac_orig, lib_ids, PARAM_NAMES_ORIG)
    subsets_stab = _search_optimal_subsets(jac_stab, lib_ids, PARAM_NAMES_STAB)

    opt4_orig_ids = subsets_orig["4"]["d_optimal"]["protocols"]
    opt4_stab_ids = subsets_stab["4"]["d_optimal"]["protocols"]
    opt4_protos = [proto_map[pid] for pid in opt4_orig_ids]

    # 3. Structural vs Practical Identifiability Diagnostics
    # (a) Higher-resolution dt=0.5 noiseless check on Opt4 (7 fixed-K params)
    J_opt4_hires_orig = np.vstack([
        _protocol_jacobian(proto_map[pid], NOMINAL_ORIG, ModulationLaw.ORIGINAL, dt=0.5)
        for pid in opt4_orig_ids
    ])
    J_opt4_hires_stab = np.vstack([
        _protocol_jacobian(proto_map[pid], NOMINAL_STAB, ModulationLaw.BOUNDED_HILL, dt=0.5)
        for pid in opt4_orig_ids
    ])
    # (b) Floating Hill half-saturation constants K_lam, K_kap (9 params) on BOUNDED_HILL
    J_opt4_9p_stab = np.vstack([
        _protocol_jacobian(proto_map[pid], NOMINAL_STAB_WITH_K, ModulationLaw.BOUNDED_HILL, dt=1.0)
        for pid in opt4_orig_ids
    ])
    # (c) Hypothetical observation of latent P(t) + E(t) on Opt4 (separates alpha_up & theta_rel)
    J_opt4_obsP_orig = np.vstack([
        _protocol_jacobian(proto_map[pid], NOMINAL_ORIG, ModulationLaw.ORIGINAL, observe_P=True)
        for pid in opt4_orig_ids
    ])
    J_opt4_obsP_stab = np.vstack([
        _protocol_jacobian(proto_map[pid], NOMINAL_STAB, ModulationLaw.BOUNDED_HILL, observe_P=True)
        for pid in opt4_orig_ids
    ])

    structural_diagnostics = {
        "opt4_orig_hires_dt0_5_E_only": _analyze_jacobian(J_opt4_hires_orig, PARAM_NAMES_ORIG),
        "opt4_stab_hires_dt0_5_E_only": _analyze_jacobian(J_opt4_hires_stab, PARAM_NAMES_STAB),
        "opt4_stab_9params_floating_K_E_only": _analyze_jacobian(J_opt4_9p_stab, PARAM_NAMES_STAB_WITH_K),
        "opt4_orig_observe_E_and_P": _analyze_jacobian(J_opt4_obsP_orig, PARAM_NAMES_ORIG),
        "opt4_stab_observe_E_and_P": _analyze_jacobian(J_opt4_obsP_stab, PARAM_NAMES_STAB),
    }

    # 4. Combined 2x2 Study (Investigation D) using Opt4 = [P1, P4, P5, P6]
    conditions_2x2 = {
        "Reference_Orig_P0": {
            "law": ModulationLaw.ORIGINAL,
            "theta": NOMINAL_ORIG,
            "bounds": BOUNDS_ORIG,
            "names": PARAM_NAMES_ORIG,
            "protos": [p0],
            "J": jac_orig["P0_BASELINE_SINGLE"],
        },
        "A_Stab_P0": {
            "law": ModulationLaw.BOUNDED_HILL,
            "theta": NOMINAL_STAB,
            "bounds": BOUNDS_STAB,
            "names": PARAM_NAMES_STAB,
            "protos": [p0],
            "J": jac_stab["P0_BASELINE_SINGLE"],
        },
        "B_Orig_Opt4": {
            "law": ModulationLaw.ORIGINAL,
            "theta": NOMINAL_ORIG,
            "bounds": BOUNDS_ORIG,
            "names": PARAM_NAMES_ORIG,
            "protos": opt4_protos,
            "J": np.vstack([jac_orig[pid] for pid in opt4_orig_ids]),
        },
        "A_plus_B_Stab_Opt4": {
            "law": ModulationLaw.BOUNDED_HILL,
            "theta": NOMINAL_STAB,
            "bounds": BOUNDS_STAB,
            "names": PARAM_NAMES_STAB,
            "protos": opt4_protos,
            "J": np.vstack([jac_stab[pid] for pid in opt4_orig_ids]),
        },
    }

    study_2x2 = {}
    for cname, spec in conditions_2x2.items():
        jac_metrics = _analyze_jacobian(spec["J"], spec["names"])
        rec_005 = _recover_parameters(spec["protos"], spec["theta"], spec["bounds"], spec["law"], noise_sigma=0.005, seeds=(101, 202))
        rec_010 = _recover_parameters(spec["protos"], spec["theta"], spec["bounds"], spec["law"], noise_sigma=0.010, seeds=(101, 202))
        study_2x2[cname] = {
            "protocols": [p.protocol_id for p in spec["protos"]],
            "param_names": spec["names"],
            "jacobian": jac_metrics,
            "recovery_sigma_0_005": rec_005,
            "recovery_sigma_0_010": rec_010,
        }

    all7_jacobians = {
        "All7_Orig": _analyze_jacobian(np.vstack([jac_orig[pid] for pid in lib_ids]), PARAM_NAMES_ORIG),
        "All7_Stab": _analyze_jacobian(np.vstack([jac_stab[pid] for pid in lib_ids]), PARAM_NAMES_STAB),
    }

    if plot_path is not None:
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
        keys_4 = ["Reference_Orig_P0", "A_Stab_P0", "B_Orig_Opt4", "A_plus_B_Stab_Opt4"]
        short_labels = ["Ref\n(Orig+P0)", "A\n(Stab+P0)", "B\n(Orig+Opt4)", "A+B\n(Stab+Opt4)"]

        conds = [study_2x2[k]["jacobian"]["condition_number"] for k in keys_4]
        bars = axes[0].bar(short_labels, conds, color=["#c0392b", "#e67e22", "#2980b9", "#27ae60"])
        axes[0].set_yscale("log")
        axes[0].set_title("Jacobian Condition Number (log)")
        axes[0].set_ylabel("cond(J)")
        axes[0].grid(True, axis="y", alpha=0.3)
        for bar, val in zip(bars, conds):
            axes[0].text(bar.get_x() + bar.get_width() / 2.0, val * 1.12, f"{val:.1f}", ha="center", va="bottom", fontsize=8)

        err_005 = [study_2x2[k]["recovery_sigma_0_005"]["mean_param_rel_error"] * 100 for k in keys_4]
        err_010 = [study_2x2[k]["recovery_sigma_0_010"]["mean_param_rel_error"] * 100 for k in keys_4]
        x = np.arange(len(short_labels))
        axes[1].bar(x - 0.18, err_005, width=0.35, color="#3498db", label="sigma=0.005")
        axes[1].bar(x + 0.18, err_010, width=0.35, color="#1f618d", label="sigma=0.010")
        axes[1].set_xticks(x); axes[1].set_xticklabels(short_labels)
        axes[1].set_title("Noisy Parameter Recovery Error (%)")
        axes[1].set_ylabel("Mean |theta_hat - theta*| / theta* (%)")
        axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend(fontsize=8)

        sizes = [int(s) for s in subsets_orig.keys()]
        d_o = [subsets_orig[str(s)]["d_optimal"]["metrics"]["d_opt_logdet"] for s in sizes]
        d_s = [subsets_stab[str(s)]["d_optimal"]["metrics"]["d_opt_logdet"] for s in sizes]
        axes[2].plot(sizes, d_o, marker="o", label="Original law (D-opt)")
        axes[2].plot(sizes, d_s, marker="s", label="Bounded Hill law (D-opt)")
        axes[2].axvline(4, color="#555555", linestyle="--", linewidth=1.0, label="Selected Opt4")
        axes[2].set_title("Subset Size vs. D-Optimality (127 subsets)")
        axes[2].set_xlabel("Number of excitation protocols selected")
        axes[2].set_ylabel("log det(J^T J)")
        axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=8)

        fig.tight_layout()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)

    elapsed = time.perf_counter() - t0
    return {
        "runtime_seconds": float(elapsed),
        "single_protocol_orig": single_protocol_orig,
        "single_protocol_stab": single_protocol_stab,
        "optimal_subsets_orig": subsets_orig,
        "optimal_subsets_stab": subsets_stab,
        "selected_opt4_orig": opt4_orig_ids,
        "selected_opt4_stab_dopt": opt4_stab_ids,
        "structural_diagnostics": structural_diagnostics,
        "all7_jacobians": all7_jacobians,
        "study_2x2": study_2x2,
    }


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    out_json = root / "results" / "metrics" / "d002_identifiability_2x2.json"
    out_plot = root / "results" / "plots" / "d002_identifiability_2x2.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    res = run_identifiability_and_2x2_study(plot_path=out_plot)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Completed in {res['runtime_seconds']:.2f}s -> {out_json}")
    for k, v in res["study_2x2"].items():
        j = v["jacobian"]
        r10 = v["recovery_sigma_0_010"]
        print(
            f"{k:20s} | cond={j['condition_number']:7.2f} | smin={j['sigma_min']:.5f} "
            f"| col={j['n_collinear_gt_0_85']} | max|r|={j['max_abs_correlation']:.4f} "
            f"| rec@0.01={r10['mean_param_rel_error']*100:5.2f}% (worst={r10['worst_trial_max_param_rel_error']*100:5.2f}%)"
        )


if __name__ == "__main__":
    main()