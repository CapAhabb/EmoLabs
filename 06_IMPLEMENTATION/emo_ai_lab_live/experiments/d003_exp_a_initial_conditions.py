"""Directive 003 — Experiment A: Unknown, Misspecified, Uncertain & Multi-Run Initial Escalation Pressure."""

from __future__ import annotations

import json
import pathlib
import time
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from emo_ai.state import EmoState
from emo_ai.escalation import ModulationLaw
from experiments.excitation_protocols import ExcitationProtocol, build_excitation_library
from experiments.identifiability_analysis import (
    BOUNDS_ORIG,
    BOUNDS_STAB,
    NOMINAL_ORIG,
    NOMINAL_STAB,
    PARAM_NAMES_ORIG,
    PARAM_NAMES_STAB,
    _analyze_jacobian,
    _simulate_protocol,
)


def _with_initial_p(proto: ExcitationProtocol, p0: float) -> ExcitationProtocol:
    s0 = EmoState.create(E=proto.initial_state.E.copy(), B=proto.initial_state.B.copy(), P=float(p0))
    return ExcitationProtocol(
        protocol_id=proto.protocol_id,
        name=proto.name,
        purpose=proto.purpose,
        initial_state=s0,
        events=proto.events,
        duration=proto.duration,
        sample_times=proto.sample_times,
    )


def _check_convergence(opt, x: np.ndarray, lb: np.ndarray, ub: np.ndarray, true_x: np.ndarray) -> tuple[bool, list[str]]:
    reasons = []
    if not opt.success:
        reasons.append(f"optimizer_status_{opt.status}")
    rel_err = np.abs(x - true_x) / np.maximum(true_x, 1e-9)
    if float(np.max(rel_err)) > 0.50:
        reasons.append(f"max_rel_err_gt_50pct({np.max(rel_err)*100:.1f}%)")
    if np.any((x - lb) / np.maximum(lb, 1e-9) < 2e-3) or np.any((ub - x) / np.maximum(ub, 1e-9) < 2e-3):
        reasons.append("hit_bound")
    return len(reasons) == 0, reasons


def _joint_jacobian(
    protos: list[ExcitationProtocol],
    true_theta: np.ndarray,
    true_p_vals: list[float],
    joint_indices: list[int],
    law: ModulationLaw,
    eps_rel: float = 1e-4,
) -> np.ndarray:
    """Compute log-parameter Jacobian for [theta (7), P_0 for proto indices in joint_indices]."""
    p_true_full = [_with_initial_p(pr, pv) for pr, pv in zip(protos, true_p_vals)]
    obs0 = np.concatenate([_simulate_protocol(p, true_theta, law) for p in p_true_full])
    full_dim = true_theta.size + len(joint_indices)
    J = np.zeros((obs0.size, full_dim), dtype=np.float64)

    for j in range(true_theta.size):
        step = true_theta[j] * eps_rel
        tp = true_theta.copy(); tp[j] += step
        tm = true_theta.copy(); tm[j] -= step
        op = np.concatenate([_simulate_protocol(p, tp, law) for p in p_true_full])
        om = np.concatenate([_simulate_protocol(p, tm, law) for p in p_true_full])
        J[:, j] = ((op - om) / (2.0 * step)) * true_theta[j]

    for k, p_idx in enumerate(joint_indices):
        pv = true_p_vals[p_idx]
        step = max(pv, 0.05) * eps_rel
        pp = list(true_p_vals); pp[p_idx] = min(0.999, pv + step)
        pm = list(true_p_vals); pm[p_idx] = max(0.0, pv - step)
        eff_step = pp[p_idx] - pm[p_idx]
        op = np.concatenate([
            _simulate_protocol(_with_initial_p(pr, pval), true_theta, law)
            for pr, pval in zip(protos, pp)
        ])
        om = np.concatenate([
            _simulate_protocol(_with_initial_p(pr, pval), true_theta, law)
            for pr, pval in zip(protos, pm)
        ])
        J[:, true_theta.size + k] = ((op - om) / eff_step) * max(pv, 0.05)
    return J


def _run_case(
    case_name: str,
    protos: list[ExcitationProtocol],
    true_theta: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    param_names: list[str],
    law: ModulationLaw,
    true_p_list: list[list[float]],
    fixed_p_prior_list: list[list[float]] | None,
    joint_indices: list[int],
    p_prior_sigma: float | None = None,
    noise_sigma: float = 0.010,
    seeds: tuple[int, ...] = (101, 202),
) -> dict:
    """Run estimation under fixed, misspecified, joint, uncertain-prior, or randomized initial P."""
    lb_t, ub_t = bounds
    n_joint = len(joint_indices)
    names = list(param_names) + [f"P0_{protos[idx].protocol_id.split('_')[0]}" for idx in joint_indices]

    # Analyze Jacobian at first true configuration
    J = _joint_jacobian(protos, true_theta, true_p_list[0], joint_indices, law)
    jac_info = _analyze_jacobian(J, names, noise_sigma=noise_sigma)

    theta_rel_errs = []
    p0_abs_errs = []
    traj_rmses = []
    failures = 0
    failure_details = []
    total_trials = 0

    for run_idx, true_p_vals in enumerate(true_p_list):
        data_protos = [_with_initial_p(pr, pv) for pr, pv in zip(protos, true_p_vals)]
        clean_obs = [_simulate_protocol(p, true_theta, law) for p in data_protos]

        for seed in seeds:
            total_trials += 1
            rng = np.random.default_rng(seed + run_idx * 17)
            noisy_obs = [np.clip(y + rng.normal(0.0, noise_sigma, size=y.shape), 0.0, 1.0) for y in clean_obs]
            x0_t = np.clip(true_theta * rng.uniform(0.72, 1.28, size=true_theta.size), lb_t * 1.02, ub_t * 0.98)

            # Determine initial/assumed P0s
            base_p_guess = list(fixed_p_prior_list[run_idx]) if fixed_p_prior_list is not None else list(true_p_vals)
            if p_prior_sigma is not None and n_joint > 0:
                p_meas = [
                    float(np.clip(true_p_vals[idx] + rng.normal(0.0, p_prior_sigma), 0.02, 0.96))
                    for idx in joint_indices
                ]
            else:
                p_meas = [float(np.clip(rng.uniform(0.20, 0.85), 0.02, 0.96)) for _ in joint_indices]

            if n_joint == 0:
                x0 = x0_t
                lb, ub = lb_t, ub_t
                true_full = true_theta
                est_protos = [_with_initial_p(pr, pv) for pr, pv in zip(protos, base_p_guess)]

                def res_fn(x: np.ndarray) -> np.ndarray:
                    return np.concatenate([_simulate_protocol(pr, x, law) - y for pr, y in zip(est_protos, noisy_obs)])
            else:
                x0 = np.concatenate([x0_t, np.array(p_meas, dtype=np.float64)])
                lb = np.concatenate([lb_t, np.full(n_joint, 0.005)])
                ub = np.concatenate([ub_t, np.full(n_joint, 0.98)])
                true_full = np.concatenate([true_theta, np.array([true_p_vals[idx] for idx in joint_indices])])

                def res_fn(x: np.ndarray) -> np.ndarray:
                    th = x[:true_theta.size]
                    p_vec = list(base_p_guess)
                    for k, idx in enumerate(joint_indices):
                        p_vec[idx] = float(x[true_theta.size + k])
                    errs = [
                        _simulate_protocol(_with_initial_p(pr, pv), th, law) - y
                        for pr, pv, y in zip(protos, p_vec, noisy_obs)
                    ]
                    if p_prior_sigma is not None:
                        prior_res = np.array([(p_vec[idx] - p_meas[k]) / (p_prior_sigma * 2.0) for k, idx in enumerate(joint_indices)])
                        errs.append(prior_res)
                    return np.concatenate(errs)

            opt = least_squares(res_fn, x0, bounds=(lb, ub), max_nfev=10, xtol=1e-3, ftol=1e-3)
            ok, reasons = _check_convergence(opt, opt.x, lb, ub, true_full)
            if not ok:
                failures += 1
                failure_details.append({"run": run_idx, "seed": seed, "reasons": reasons})

            est_theta = opt.x[:true_theta.size]
            theta_rel_errs.append(np.abs(est_theta - true_theta) / true_theta)
            if n_joint > 0:
                est_p = opt.x[true_theta.size:]
                true_p_sub = np.array([true_p_vals[idx] for idx in joint_indices])
                p0_abs_errs.append(np.abs(est_p - true_p_sub))

            # Clean trajectory RMSE under estimated params (and estimated/assumed P0s)
            pred_p = list(base_p_guess)
            for k, idx in enumerate(joint_indices):
                pred_p[idx] = float(opt.x[true_theta.size + k])
            pred_clean = np.concatenate([
                _simulate_protocol(_with_initial_p(pr, pv), est_theta, law)
                for pr, pv in zip(protos, pred_p)
            ])
            traj_rmses.append(float(np.sqrt(np.mean((pred_clean - np.concatenate(clean_obs)) ** 2))))

    mean_theta_per_param = np.mean(np.vstack(theta_rel_errs), axis=0)
    return {
        "case": case_name,
        "n_params": len(names),
        "param_names": names,
        "total_trials": total_trials,
        "convergence_failures": failures,
        "convergence_failure_rate": float(failures / max(total_trials, 1)),
        "failure_details": failure_details,
        "mean_theta_rel_error": float(np.mean(mean_theta_per_param)),
        "worst_theta_param_rel_error": float(np.max(np.vstack(theta_rel_errs))),
        "per_theta_param_mean_rel_error": {param_names[i]: float(mean_theta_per_param[i]) for i in range(len(param_names))},
        "mean_p0_abs_error": float(np.mean(np.concatenate(p0_abs_errs))) if p0_abs_errs else None,
        "mean_clean_traj_rmse": float(np.mean(traj_rmses)),
        "jacobian": jac_info,
    }


def run_experiment_a(
    plot_path: pathlib.Path | None = None,
    laws: tuple[str, ...] = ("ORIGINAL", "BOUNDED_HILL"),
    existing_results: dict | None = None,
) -> dict:
    t0 = time.perf_counter()
    lib = build_excitation_library()
    pmap = {p.protocol_id: p for p in lib}
    opt4 = [pmap["P1_BRIEF_HIGH"], pmap["P4_VARIABLE_AMPLITUDE"], pmap["P5_ESCALATION_RECOVERY"], pmap["P6_INITIAL_P_VARIATION"]]

    law_specs = {
        "ORIGINAL": (ModulationLaw.ORIGINAL, NOMINAL_ORIG, BOUNDS_ORIG, PARAM_NAMES_ORIG),
        "BOUNDED_HILL": (ModulationLaw.BOUNDED_HILL, NOMINAL_STAB, BOUNDS_STAB, PARAM_NAMES_STAB),
    }

    results = dict(existing_results) if existing_results else {}
    for law_label in laws:
        law, theta, bounds, pnames = law_specs[law_label]
        cases = {}
        # 1. Known P6(0) = 0.65
        cases["A1_Known_P6_0_65"] = _run_case(
            "A1_Known_P6_0_65", opt4, theta, bounds, pnames, law,
            true_p_list=[[0.0, 0.0, 0.0, 0.65]],
            fixed_p_prior_list=[[0.0, 0.0, 0.0, 0.65]],
            joint_indices=[],
            seeds=(101, 202),
        )
        # 2. Unknown P6(0)=0.65 falsely assumed 0.0
        cases["A2_Misspecified_Assumed_Zero"] = _run_case(
            "A2_Misspecified_Assumed_Zero", opt4, theta, bounds, pnames, law,
            true_p_list=[[0.0, 0.0, 0.0, 0.65]],
            fixed_p_prior_list=[[0.0, 0.0, 0.0, 0.0]],
            joint_indices=[],
            seeds=(101, 202),
        )
        # 3. Joint estimation of (theta, P6(0)) from unknown P6(0)=0.65
        cases["A3_Joint_Theta_And_P6"] = _run_case(
            "A3_Joint_Theta_And_P6", opt4, theta, bounds, pnames, law,
            true_p_list=[[0.0, 0.0, 0.0, 0.65]],
            fixed_p_prior_list=[[0.0, 0.0, 0.0, 0.65]],
            joint_indices=[3],
            seeds=(101, 202),
        )
        # 4. Measurement uncertainty in P6(0) (sigma_P0 = 0.15) with regularized joint estimation
        cases["A4_Uncertain_P6_Prior_Sigma0_15"] = _run_case(
            "A4_Uncertain_P6_Prior_Sigma0_15", opt4, theta, bounds, pnames, law,
            true_p_list=[[0.0, 0.0, 0.0, 0.65]],
            fixed_p_prior_list=[[0.0, 0.0, 0.0, 0.65]],
            joint_indices=[3],
            p_prior_sigma=0.15,
            seeds=(101, 202),
        )
        # 5. Randomized P6(0) across repeated runs [0.25, 0.45, 0.65, 0.85]
        cases["A5_Randomized_P6_Runs"] = _run_case(
            "A5_Randomized_P6_Runs", opt4, theta, bounds, pnames, law,
            true_p_list=[[0.0, 0.0, 0.0, pv] for pv in (0.25, 0.45, 0.65, 0.85)],
            fixed_p_prior_list=[[0.0, 0.0, 0.0, 0.5] for _ in range(4)],
            joint_indices=[3],
            seeds=(101,),
        )
        # 6. All 4 protocols start from different unknown P(0) -> 11-parameter joint estimation
        cases["A6_All4_Unknown_P0"] = _run_case(
            "A6_All4_Unknown_P0", opt4, theta, bounds, pnames, law,
            true_p_list=[[0.15, 0.35, 0.10, 0.70]],
            fixed_p_prior_list=[[0.15, 0.35, 0.10, 0.70]],
            joint_indices=[0, 1, 2, 3],
            seeds=(101, 202),
        )
        results[law_label] = cases

    if plot_path is not None and "ORIGINAL" in results and "BOUNDED_HILL" in results:
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
        ckeys = [
            "A1_Known_P6_0_65",
            "A2_Misspecified_Assumed_Zero",
            "A3_Joint_Theta_And_P6",
            "A4_Uncertain_P6_Prior_Sigma0_15",
            "A5_Randomized_P6_Runs",
            "A6_All4_Unknown_P0",
        ]
        clabels = ["A1\nKnown P6", "A2\nWrong P6=0", "A3\nJoint P6", "A4\nNoisy Prior", "A5\nRand P6", "A6\nAll4 Joint"]
        x = np.arange(len(ckeys))

        orig_err = [results["ORIGINAL"][k]["mean_theta_rel_error"] * 100 for k in ckeys]
        stab_err = [results["BOUNDED_HILL"][k]["mean_theta_rel_error"] * 100 for k in ckeys]
        axes[0].bar(x - 0.18, orig_err, width=0.35, color="#2980b9", label="ORIGINAL")
        axes[0].bar(x + 0.18, stab_err, width=0.35, color="#27ae60", label="BOUNDED_HILL")
        axes[0].set_xticks(x); axes[0].set_xticklabels(clabels, fontsize=8)
        axes[0].set_title("Mean Parameter Error (sigma=0.01)")
        axes[0].set_ylabel("Mean |theta_hat - theta*| / theta* (%)")
        axes[0].grid(True, axis="y", alpha=0.3); axes[0].legend(fontsize=8)

        orig_cond = [results["ORIGINAL"][k]["jacobian"]["condition_number"] for k in ckeys]
        stab_cond = [results["BOUNDED_HILL"][k]["jacobian"]["condition_number"] for k in ckeys]
        axes[1].bar(x - 0.18, orig_cond, width=0.35, color="#2980b9", label="ORIGINAL")
        axes[1].bar(x + 0.18, stab_cond, width=0.35, color="#27ae60", label="BOUNDED_HILL")
        axes[1].set_yscale("log")
        axes[1].set_xticks(x); axes[1].set_xticklabels(clabels, fontsize=8)
        axes[1].set_title("Jacobian Condition Number (log)")
        axes[1].set_ylabel("cond(J)")
        axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend(fontsize=8)

        orig_fail = [results["ORIGINAL"][k]["convergence_failure_rate"] * 100 for k in ckeys]
        stab_fail = [results["BOUNDED_HILL"][k]["convergence_failure_rate"] * 100 for k in ckeys]
        axes[2].bar(x - 0.18, orig_fail, width=0.35, color="#c0392b", label="ORIGINAL fail %")
        axes[2].bar(x + 0.18, stab_fail, width=0.35, color="#e67e22", label="BOUNDED_HILL fail %")
        axes[2].set_xticks(x); axes[2].set_xticklabels(clabels, fontsize=8)
        axes[2].set_ylim(0, 108)
        axes[2].set_title("Recovery Failure Rate (>50% err or bound)")
        axes[2].set_ylabel("Failure Rate (%)")
        axes[2].grid(True, axis="y", alpha=0.3); axes[2].legend(fontsize=8)

        fig.tight_layout()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)

    return {"runtime_seconds": float(time.perf_counter() - t0), "results": results}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--law", choices=["ORIGINAL", "BOUNDED_HILL", "ALL"], default="ALL")
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    out_json = root / "results" / "metrics" / "d003_exp_a_initial_conditions.json"
    out_plot = root / "results" / "plots" / "d003_exp_a_initial_conditions.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    existing = None
    if out_json.exists():
        existing = json.loads(out_json.read_text(encoding="utf-8")).get("results", {})
    laws = ("ORIGINAL", "BOUNDED_HILL") if args.law == "ALL" else (args.law,)
    res = run_experiment_a(plot_path=out_plot, laws=laws, existing_results=existing)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp A ({args.law}) completed in {res['runtime_seconds']:.2f}s -> {out_json}")
    for law_k in laws:
        cases = res["results"][law_k]
        print(f"=== {law_k} ===")
        for cname, v in cases.items():
            j = v["jacobian"]
            print(
                f"  {cname:32s} | n={v['n_params']:2d} | rank={j['rank']:2d} | cond={j['condition_number']:7.1f} "
                f"| smin={j['sigma_min']:.5f} | mean_err={v['mean_theta_rel_error']*100:6.2f}% "
                f"| worst={v['worst_theta_param_rel_error']*100:6.2f}% | fail={v['convergence_failures']}/{v['total_trials']} "
                f"| p0_err={v['mean_p0_abs_error']}"
            )


if __name__ == "__main__":
    main()