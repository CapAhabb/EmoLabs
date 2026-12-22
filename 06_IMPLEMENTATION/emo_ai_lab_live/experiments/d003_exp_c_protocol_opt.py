"""Directive 003 — Experiment C: Zero-Oracle Excitation Protocol Optimization vs Opt4."""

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
from experiments.identifiability_analysis import (
    BOUNDS_ORIG,
    BOUNDS_STAB,
    NOMINAL_ORIG,
    NOMINAL_STAB,
    PARAM_NAMES_ORIG,
    PARAM_NAMES_STAB,
    _analyze_jacobian,
)


def build_extended_zero_oracle_library() -> list[ExcitationProtocol]:
    """Return P1..P5, P7 (zero-oracle P(0)=0) plus new P8..P11 realistic excitation protocols."""
    base_lib = [p for p in build_excitation_library() if p.protocol_id != "P6_INITIAL_P_VARIATION"]
    base_init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6, P=0.0)

    # P8: Primed probe (physically induces high P from P(0)=0, pauses for E drop, then probes modulated response)
    p8_events = [
        ObservationEvent(0.0, 28.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.88, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
        ObservationEvent(42.0, 54.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.45, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True),
    ]
    p8_times = sorted(set(list(np.arange(0.0, 62.0, 2.0)) + list(np.arange(60.0, 141.0, 5.0))))
    p8 = ExcitationProtocol(
        protocol_id="P8_PRIMED_PROBE",
        name="Endogenous primed probe (P(0)=0)",
        purpose="Physically replaces oracle P6(0)=0.65 by priming P via observed burst then probing after short E-rest.",
        initial_state=base_init,
        events=p8_events,
        duration=140.0,
        sample_times=[float(t) for t in p8_times],
    )

    # P9: Multi-frequency chirp burst train
    p9_events = [
        ObservationEvent(0.0, 4.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.75, 0, 0, 0, 0, 0), corroborated=True),
        ObservationEvent(10.0, 14.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.75, 0, 0, 0, 0, 0), corroborated=True),
        ObservationEvent(22.0, 30.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.65, 0, 0, 0, 0, 0), corroborated=True),
        ObservationEvent(44.0, 58.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.55, 0, 0, 0, 0, 0), corroborated=True),
        ObservationEvent(80.0, 98.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.35, 0, 0, 0, 0, 0), corroborated=True),
    ]
    p9_times = list(np.arange(0.0, 145.0, 3.0))
    p9 = ExcitationProtocol(
        protocol_id="P9_CHIRP_FREQUENCY",
        name="Variable-frequency chirp bursts",
        purpose="Excite fast primary bandwidth and slower escalation timescale in a single schedule.",
        initial_state=base_init,
        events=p9_events,
        duration=144.0,
        sample_times=[float(t) for t in p9_times],
    )

    # P10: Descending amplitude staircase (0.88 -> 0.48 -> 0.22 -> 0.08)
    p10_events = [
        ObservationEvent(0.0, 15.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.88, 0, 0, 0, 0, 0), corroborated=True),
        ObservationEvent(30.0, 45.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.48, 0, 0, 0, 0, 0), corroborated=True),
        ObservationEvent(60.0, 75.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.22, 0, 0, 0, 0, 0), corroborated=True),
        ObservationEvent(90.0, 105.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.08, 0, 0, 0, 0, 0), corroborated=True),
    ]
    p10_times = list(np.arange(0.0, 141.0, 3.0))
    p10 = ExcitationProtocol(
        protocol_id="P10_DESCENDING_STAIRCASE",
        name="Descending amplitude staircase",
        purpose="Test sequence asymmetry: low-amplitude steps probe high-P modulated (lambda, kappa).",
        initial_state=base_init,
        events=p10_events,
        duration=140.0,
        sample_times=[float(t) for t in p10_times],
    )

    # P11: Two-stage buildup with asymmetric recovery windows
    p11_events = [
        ObservationEvent(0.0, 15.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.75, 0, 0, 0, 0, 0), corroborated=True),
        ObservationEvent(35.0, 65.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.60, 0, 0, 0, 0, 0), corroborated=True),
    ]
    p11_times = sorted(set(list(np.arange(0.0, 70.0, 3.0)) + list(np.arange(68.0, 181.0, 4.0))))
    p11 = ExcitationProtocol(
        protocol_id="P11_TWO_STAGE_RECOVERY",
        name="Two-stage recovery schedule",
        purpose="Probe alpha_down and lambda(P) across short inter-pulse and long post-drive recovery tails.",
        initial_state=base_init,
        events=p11_events,
        duration=180.0,
        sample_times=[float(t) for t in p11_times],
    )

    return [*base_lib, p8, p9, p10, p11]


def _sim(proto: ExcitationProtocol, theta: np.ndarray, law: ModulationLaw, k_lam: float, k_kap: float, hill_n: float) -> np.ndarray:
    lam0, kap0, a_up, a_dn, th_rel, p5, p6 = [float(x) for x in theta]
    if law == ModulationLaw.ORIGINAL:
        esc = EscalationConfig(
            alpha_up=a_up, alpha_down=a_dn, theta_rel=np.full(6, th_rel),
            mod_lambda=np.full(6, p5), mod_kappa=np.full(6, p6),
            modulation_law=ModulationLaw.ORIGINAL,
        )
    else:
        esc = EscalationConfig(
            alpha_up=a_up, alpha_down=a_dn, theta_rel=np.full(6, th_rel),
            delta_lambda_max=np.full(6, p5), delta_kappa_max=np.full(6, p6),
            k_sat_lambda=k_lam, k_sat_kappa=k_kap, hill_n=hill_n,
            modulation_law=ModulationLaw.BOUNDED_HILL,
        )
    cfg = SimulationConfig(
        architecture=ArchitectureType.B1,
        primary=PrimaryConfig(lambda_0=np.full(6, lam0), kappa_0=np.full(6, kap0)),
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
        escalation=esc,
        integration_method=IntegrationMethod.RK4,
        dt=1.0,
    )
    custom = proto.sample_times if proto.protocol_id == "P7_IRREGULAR_TIMING" else None
    res = run_simulation(proto.initial_state, proto.events, duration=proto.duration, cfg=cfg, custom_times=custom)
    idx = [int(np.argmin(np.abs(res.t_hist - t))) for t in proto.sample_times]
    return res.E_hist[idx, 0]


def _jac(proto: ExcitationProtocol, theta: np.ndarray, law: ModulationLaw, k_lam: float, k_kap: float, hill_n: float) -> np.ndarray:
    obs0 = _sim(proto, theta, law, k_lam, k_kap, hill_n)
    J = np.zeros((obs0.size, theta.size), dtype=np.float64)
    for j in range(theta.size):
        step = theta[j] * 1e-4
        tp = theta.copy(); tp[j] += step
        tm = theta.copy(); tm[j] -= step
        J[:, j] = ((_sim(proto, tp, law, k_lam, k_kap, hill_n) - _sim(proto, tm, law, k_lam, k_kap, hill_n)) / (2.0 * step)) * theta[j]
    return J


def _recover_suite(
    protos: list[ExcitationProtocol],
    true_theta: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    law: ModulationLaw,
    k_lam: float, k_kap: float, hill_n: float,
    noise_sigma: float,
    seeds: tuple[int, ...],
) -> dict:
    clean_obs = [_sim(p, true_theta, law, k_lam, k_kap, hill_n) for p in protos]
    lb, ub = bounds
    rel_errs, rmses = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        noisy = [np.clip(y + rng.normal(0.0, noise_sigma, size=y.shape), 0.0, 1.0) for y in clean_obs]
        x0 = np.clip(true_theta * rng.uniform(0.70, 1.30, size=true_theta.size), lb * 1.02, ub * 0.98)

        def res_fn(x: np.ndarray) -> np.ndarray:
            return np.concatenate([_sim(pr, x, law, k_lam, k_kap, hill_n) - y for pr, y in zip(protos, noisy)])

        opt = least_squares(res_fn, x0, bounds=(lb, ub), max_nfev=12, xtol=1e-3, ftol=1e-3)
        rel_errs.append(np.abs(opt.x - true_theta) / true_theta)
        pred = np.concatenate([_sim(pr, opt.x, law, k_lam, k_kap, hill_n) for pr in protos])
        rmses.append(float(np.sqrt(np.mean((pred - np.concatenate(clean_obs)) ** 2))))
    arr = np.vstack(rel_errs)
    return {
        "noise_sigma": noise_sigma,
        "n_trials": len(seeds),
        "mean_param_rel_error": float(np.mean(arr)),
        "worst_trial_max_param_rel_error": float(np.max(arr)),
        "per_param_mean_rel_error": [float(x) for x in np.mean(arr, axis=0)],
        "mean_clean_traj_rmse": float(np.mean(rmses)),
    }


def run_experiment_c(
    plot_path: pathlib.Path | None = None,
    models: tuple[str, ...] = ("ORIGINAL", "BOUNDED_HILL_std", "BOUNDED_HILL_n2_K45"),
    existing: dict | None = None,
) -> dict:
    t0 = time.perf_counter()
    full_lib = build_excitation_library()
    opt4_map = {p.protocol_id: p for p in full_lib}
    opt4 = [opt4_map["P1_BRIEF_HIGH"], opt4_map["P4_VARIABLE_AMPLITUDE"], opt4_map["P5_ESCALATION_RECOVERY"], opt4_map["P6_INITIAL_P_VARIATION"]]

    zero_lib = build_extended_zero_oracle_library()
    zmap = {p.protocol_id: p for p in zero_lib}
    z_ids = [p.protocol_id for p in zero_lib]

    model_specs = {
        "ORIGINAL": (ModulationLaw.ORIGINAL, NOMINAL_ORIG, BOUNDS_ORIG, PARAM_NAMES_ORIG, 0.35, 0.20, 1.0),
        "BOUNDED_HILL_std": (ModulationLaw.BOUNDED_HILL, NOMINAL_STAB, BOUNDS_STAB, PARAM_NAMES_STAB, 0.35, 0.20, 1.0),
        "BOUNDED_HILL_n2_K45": (ModulationLaw.BOUNDED_HILL, NOMINAL_STAB, BOUNDS_STAB, PARAM_NAMES_STAB, 0.45, 0.45, 2.0),
    }

    single_metrics = dict(existing.get("single_protocol_metrics", {})) if existing else {}
    best_zero_oracle_4 = dict(existing.get("best_zero_oracle_4", {})) if existing else {}
    suite_comparisons = dict(existing.get("suite_comparisons", {})) if existing else {}

    for mlabel in models:
        law, th, bnd, pnames, kl, kk, hn = model_specs[mlabel]
        jmap = {p.protocol_id: _jac(p, th, law, kl, kk, hn) for p in zero_lib}
        single_metrics[mlabel] = {pid: _analyze_jacobian(J, pnames) for pid, J in jmap.items()}

        best_d, best_e = None, None
        for comb in itertools.combinations(z_ids, 4):
            J = np.vstack([jmap[c] for c in comb])
            a = _analyze_jacobian(J, pnames)
            if best_d is None or a["d_opt_logdet"] > best_d["metrics"]["d_opt_logdet"]:
                best_d = {"protocols": list(comb), "metrics": a}
            if best_e is None or a["sigma_min"] > best_e["metrics"]["sigma_min"]:
                best_e = {"protocols": list(comb), "metrics": a}
        best_zero_oracle_4[mlabel] = {"d_optimal": best_d, "e_optimal": best_e}

        z_d_protos = [zmap[pid] for pid in best_d["protocols"]]
        z_e_protos = [zmap[pid] for pid in best_e["protocols"]]
        J_opt4 = np.vstack([_jac(p, th, law, kl, kk, hn) for p in opt4])

        suites = {
            "Opt4_OracleP6": (opt4, _analyze_jacobian(J_opt4, pnames)),
            "ZeroOracle_Dopt4": (z_d_protos, best_d["metrics"]),
        }
        if best_e["protocols"] != best_d["protocols"]:
            suites["ZeroOracle_Eopt4"] = (z_e_protos, best_e["metrics"])

        comp = {}
        for sname, (sprotos, sjac) in suites.items():
            rec_005 = _recover_suite(sprotos, th, bnd, law, kl, kk, hn, 0.005, (101,))
            rec_010 = _recover_suite(sprotos, th, bnd, law, kl, kk, hn, 0.010, (101, 202))
            rec_020 = _recover_suite(sprotos, th, bnd, law, kl, kk, hn, 0.020, (101,))
            comp[sname] = {
                "protocols": [p.protocol_id for p in sprotos],
                "jacobian": sjac,
                "recovery_0_005": rec_005,
                "recovery_0_010": rec_010,
                "recovery_0_020": rec_020,
            }
        suite_comparisons[mlabel] = comp

    all_keys = ("ORIGINAL", "BOUNDED_HILL_std", "BOUNDED_HILL_n2_K45")
    if plot_path is not None and all(k in suite_comparisons for k in all_keys):
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
        models_l = list(all_keys)
        x = np.arange(len(models_l))

        cond_opt4 = [suite_comparisons[m]["Opt4_OracleP6"]["jacobian"]["condition_number"] for m in models_l]
        cond_z4 = [suite_comparisons[m]["ZeroOracle_Dopt4"]["jacobian"]["condition_number"] for m in models_l]
        axes[0].bar(x - 0.18, cond_opt4, width=0.35, color="#7f8c8d", label="Opt4 (Oracle P6)")
        axes[0].bar(x + 0.18, cond_z4, width=0.35, color="#2980b9", label="Zero-Oracle D-opt4")
        axes[0].set_xticks(x); axes[0].set_xticklabels(["ORIGINAL", "Hill\nn=1,K=.2", "Hill\nn=2,K=.45"], fontsize=8)
        axes[0].set_title("Condition Number: Oracle Opt4 vs Zero-Oracle")
        axes[0].set_ylabel("cond(J)")
        axes[0].grid(True, axis="y", alpha=0.3); axes[0].legend(fontsize=8)

        err_opt4 = [suite_comparisons[m]["Opt4_OracleP6"]["recovery_0_010"]["mean_param_rel_error"] * 100 for m in models_l]
        err_z4 = [suite_comparisons[m]["ZeroOracle_Dopt4"]["recovery_0_010"]["mean_param_rel_error"] * 100 for m in models_l]
        axes[1].bar(x - 0.18, err_opt4, width=0.35, color="#7f8c8d", label="Opt4 (Oracle P6)")
        axes[1].bar(x + 0.18, err_z4, width=0.35, color="#27ae60", label="Zero-Oracle D-opt4")
        axes[1].set_xticks(x); axes[1].set_xticklabels(["ORIGINAL", "Hill\nn=1,K=.2", "Hill\nn=2,K=.45"], fontsize=8)
        axes[1].set_title("Mean Recovery Error (sigma=0.010)")
        axes[1].set_ylabel("Mean Error (%)")
        axes[1].grid(True, axis="y", alpha=0.3); axes[1].legend(fontsize=8)

        sigs = [0.005, 0.010, 0.020]
        for m, col, lbl in [("ORIGINAL", "#2980b9", "ORIGINAL (Zero-Oracle)"), ("BOUNDED_HILL_std", "#e67e22", "Hill n=1 (Zero-Oracle)"), ("BOUNDED_HILL_n2_K45", "#27ae60", "Hill n=2,K=.45 (Zero-Oracle)")]:
            vals = [suite_comparisons[m]["ZeroOracle_Dopt4"][k]["mean_param_rel_error"] * 100 for k in ("recovery_0_005", "recovery_0_010", "recovery_0_020")]
            axes[2].plot(sigs, vals, marker="o", color=col, label=lbl)
        axes[2].set_title("Zero-Oracle Recovery vs. Noise")
        axes[2].set_xlabel("Observation noise sigma"); axes[2].set_ylabel("Mean Error (%)")
        axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=7)

        fig.tight_layout()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)

    return {
        "runtime_seconds": float(time.perf_counter() - t0),
        "single_protocol_metrics": single_metrics,
        "best_zero_oracle_4": best_zero_oracle_4,
        "suite_comparisons": suite_comparisons,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["ORIGINAL", "BOUNDED_HILL_std", "BOUNDED_HILL_n2_K45", "ALL"], default="ALL")
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parents[1]
    out_json = root / "results" / "metrics" / "d003_exp_c_protocol_opt.json"
    out_plot = root / "results" / "plots" / "d003_exp_c_protocol_opt.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)

    existing = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else None
    models = ("ORIGINAL", "BOUNDED_HILL_std", "BOUNDED_HILL_n2_K45") if args.model == "ALL" else (args.model,)
    res = run_experiment_c(plot_path=out_plot, models=models, existing=existing)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp C ({args.model}) completed in {res['runtime_seconds']:.2f}s -> {out_json}")
    for mlabel in models:
        suites = res["suite_comparisons"][mlabel]
        print(f"=== {mlabel} ===")
        for sname, v in suites.items():
            j = v["jacobian"]
            r10 = v["recovery_0_010"]
            r20 = v["recovery_0_020"]
            print(
                f"  {sname:18s} {v['protocols']} | cond={j['condition_number']:6.1f} | smin={j['sigma_min']:.5f} "
                f"| col={j['n_collinear_gt_0_85']} | err@0.01={r10['mean_param_rel_error']*100:5.2f}% "
                f"(worst={r10['worst_trial_max_param_rel_error']*100:5.2f}%) | err@0.02={r20['mean_param_rel_error']*100:5.2f}%"
            )


if __name__ == "__main__":
    main()