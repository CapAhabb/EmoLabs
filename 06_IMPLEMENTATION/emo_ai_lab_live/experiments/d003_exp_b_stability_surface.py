"""Directive 003 — Experiment B: Stability-vs-Observability Operating Regions."""

from __future__ import annotations

import json
import pathlib
import time
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig, ModulationLaw, compute_modulated_primary_params
from emo_ai.integration import IntegrationMethod
from emo_ai.simulation import SimulationConfig, run_simulation
from experiments.excitation_protocols import build_excitation_library
from experiments.identifiability_analysis import (
    BOUNDS_STAB,
    NOMINAL_ORIG,
    NOMINAL_STAB,
    PARAM_NAMES_ORIG,
    PARAM_NAMES_STAB,
    _analyze_jacobian,
    _protocol_jacobian,
    _recover_parameters,
)


def _steady_state(u_val: float, primary: PrimaryConfig, esc: EscalationConfig, B_val: float = 0.20) -> tuple[float, float, float]:
    B_vec = np.full(6, B_val, dtype=np.float64)

    def residual(P_val: float) -> float:
        lam, kap, _, _ = compute_modulated_primary_params(primary, B_vec, np.array([P_val]), ArchitectureType.B1, 0, esc)
        E_star = (float(lam[0]) * B_val + float(kap[0]) * u_val) / (float(lam[0]) + float(kap[0]) * u_val)
        R_pos = max(0.0, (E_star - B_val) / (1.0 - B_val))
        exc = max(0.0, R_pos - float(esc.theta_rel[0]))
        drive = float(esc.weights[0]) * (exc ** esc.power_p) + esc.shock_eta * u_val
        P_rhs = (esc.alpha_up * drive) / (esc.alpha_up * drive + esc.alpha_down)
        return P_rhs - P_val

    P_star = float(brentq(residual, 0.0, 1.0 - 1e-12, xtol=1e-9))
    lam, kap, _, _ = compute_modulated_primary_params(primary, B_vec, np.array([P_star]), ArchitectureType.B1, 0, esc)
    E_star = float((lam[0] * B_val + kap[0] * u_val) / (lam[0] + kap[0] * u_val))
    gain = float((kap[0] / lam[0]) / (primary.kappa_0[0] / primary.lambda_0[0]))
    return E_star, P_star, gain


def _eval_config_jacobian_opt4(
    opt4_protos: list,
    law: ModulationLaw,
    theta7: np.ndarray,
    k_sat_lam: float,
    k_sat_kap: float,
    hill_n: float,
    noise_sigma: float = 0.010,
) -> dict:
    """Compute Opt4 Jacobian for either ORIGINAL or generalized BOUNDED_HILL."""
    from experiments.identifiability_analysis import _simulate_protocol

    def sim_custom(proto, th):
        lam0, kap0, a_up, a_dn, th_rel, p5, p6 = [float(x) for x in th]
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
                k_sat_lambda=k_sat_lam, k_sat_kappa=k_sat_kap, hill_n=hill_n,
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
        res = run_simulation(proto.initial_state, proto.events, duration=proto.duration, cfg=cfg)
        idx = [int(np.argmin(np.abs(res.t_hist - t))) for t in proto.sample_times]
        return res.E_hist[idx, 0]

    J_blocks = []
    for pr in opt4_protos:
        obs0 = sim_custom(pr, theta7)
        Jp = np.zeros((obs0.size, theta7.size), dtype=np.float64)
        for j in range(theta7.size):
            step = theta7[j] * 1e-4
            tp = theta7.copy(); tp[j] += step
            tm = theta7.copy(); tm[j] -= step
            Jp[:, j] = ((sim_custom(pr, tp) - sim_custom(pr, tm)) / (2.0 * step)) * theta7[j]
        J_blocks.append(Jp)
    J = np.vstack(J_blocks)
    names = PARAM_NAMES_ORIG if law == ModulationLaw.ORIGINAL else PARAM_NAMES_STAB
    return _analyze_jacobian(J, names, noise_sigma=noise_sigma)


def run_experiment_b(plot_path: pathlib.Path | None = None) -> dict:
    t0 = time.perf_counter()
    lib = build_excitation_library()
    pmap = {p.protocol_id: p for p in lib}
    opt4 = [pmap["P1_BRIEF_HIGH"], pmap["P4_VARIABLE_AMPLITUDE"], pmap["P5_ESCALATION_RECOVERY"], pmap["P6_INITIAL_P_VARIATION"]]
    primary_stab = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.20))
    E_A_010 = (0.05 * 0.20 + 0.20 * 0.10) / (0.05 + 0.20 * 0.10)

    # 1. Parameter sweep across gain, Hill exponent n, and half-saturation K
    sweep_rows = []
    # Reference ORIGINAL baseline
    esc_orig = EscalationConfig(modulation_law=ModulationLaw.ORIGINAL)
    e028_o, p028_o, g028_o = _steady_state(0.28, primary_stab, esc_orig)
    e010_o, _, _ = _steady_state(0.10, primary_stab, esc_orig)
    jac_o = _eval_config_jacobian_opt4(opt4, ModulationLaw.ORIGINAL, NOMINAL_ORIG, 0.35, 0.20, 1.0)
    sweep_rows.append({
        "label": "ORIGINAL(m=2.0,1.5)",
        "law": "ORIGINAL",
        "d_lam": 2.0, "d_kap": 1.5, "k_lam": None, "k_kap": None, "hill_n": None,
        "E_star_0_28": e028_o, "P_star_0_28": p028_o, "E_star_0_10": e010_o,
        "cliff_delta_0_10": e010_o - E_A_010,
        "max_gain_P1": 7.50,
        "stable_region": bool(e028_o <= 0.82 and (e010_o - E_A_010) <= 0.18),
        "cond": jac_o["condition_number"], "sigma_min": jac_o["sigma_min"],
        "d_opt": jac_o["d_opt_logdet"], "max_ci95_0_01": max(jac_o["relative_95pct_ci_halfwidth_sigma0_01"].values()),
    })

    # Bounded Hill systematic sweep:
    # (a) Gain sweep at K=(0.35, 0.20), n=1.0
    # (b) Half-saturation K sweep at gain=(0.55, 0.45), n=1.0
    # (c) Hill exponent n sweep at gain=(0.55, 0.45), K=(0.35, 0.20) and K=(0.45, 0.45)
    configs = [
        ("Hill_lowGain(0.35,0.25)", 0.35, 0.25, 0.35, 0.20, 1.0),
        ("Hill_std(0.55,0.45)_K(0.35,0.20)", 0.55, 0.45, 0.35, 0.20, 1.0),
        ("Hill_highGain(0.75,0.85)", 0.75, 0.85, 0.35, 0.20, 1.0),
        ("Hill_lowK(0.15,0.15)", 0.55, 0.45, 0.15, 0.15, 1.0),
        ("Hill_midK(0.35,0.35)", 0.55, 0.45, 0.35, 0.35, 1.0),
        ("Hill_highK(0.55,0.55)", 0.55, 0.45, 0.55, 0.55, 1.0),
        ("Hill_veryHighK(0.75,0.75)", 0.55, 0.45, 0.75, 0.75, 1.0),
        ("Hill_n1_5_K(0.35,0.20)", 0.55, 0.45, 0.35, 0.20, 1.5),
        ("Hill_n2_0_K(0.35,0.20)", 0.55, 0.45, 0.35, 0.20, 2.0),
        ("Hill_n3_0_K(0.35,0.20)", 0.55, 0.45, 0.35, 0.20, 3.0),
        ("Hill_n2_0_K(0.45,0.45)", 0.55, 0.45, 0.45, 0.45, 2.0),
        ("Hill_highGain_highK(0.70,0.75,K0.55)", 0.70, 0.75, 0.55, 0.55, 1.0),
    ]
    for label, d_lam, d_kap, k_lam, k_kap, hn in configs:
        esc = EscalationConfig(
            modulation_law=ModulationLaw.BOUNDED_HILL,
            delta_lambda_max=np.full(6, d_lam),
            delta_kappa_max=np.full(6, d_kap),
            k_sat_lambda=k_lam,
            k_sat_kappa=k_kap,
            hill_n=hn,
        )
        e028, p028, _ = _steady_state(0.28, primary_stab, esc)
        e010, _, _ = _steady_state(0.10, primary_stab, esc)
        lam1, kap1, _, _ = compute_modulated_primary_params(primary_stab, np.full(6, 0.20), np.array([1.0]), ArchitectureType.B1, 0, esc)
        max_gain = float((kap1[0] / lam1[0]) / (primary_stab.kappa_0[0] / primary_stab.lambda_0[0]))
        th7 = NOMINAL_STAB.copy(); th7[5] = d_lam; th7[6] = d_kap
        jac = _eval_config_jacobian_opt4(opt4, ModulationLaw.BOUNDED_HILL, th7, k_lam, k_kap, hn)
        stable = bool(e028 <= 0.82 and (e010 - E_A_010) <= 0.18)
        sweep_rows.append({
            "label": label, "law": "BOUNDED_HILL",
            "d_lam": d_lam, "d_kap": d_kap, "k_lam": k_lam, "k_kap": k_kap, "hill_n": hn,
            "E_star_0_28": e028, "P_star_0_28": p028, "E_star_0_10": e010,
            "cliff_delta_0_10": e010 - E_A_010,
            "max_gain_P1": max_gain,
            "stable_region": stable,
            "cond": jac["condition_number"], "sigma_min": jac["sigma_min"],
            "d_opt": jac["d_opt_logdet"], "max_ci95_0_01": max(jac["relative_95pct_ci_halfwidth_sigma0_01"].values()),
        })

    # 2. Initial escalation pressure P(0) stability / bistability check across u in [0.08, 0.10, 0.20, 0.28]
    init_p_stability = {}
    for lname, esc in [
        ("ORIGINAL", esc_orig),
        ("BOUNDED_HILL_std", EscalationConfig(
            modulation_law=ModulationLaw.BOUNDED_HILL,
            delta_lambda_max=np.full(6, 0.55), delta_kappa_max=np.full(6, 0.45),
            k_sat_lambda=0.35, k_sat_kappa=0.20, hill_n=1.0,
        )),
        ("BOUNDED_HILL_n2_K45", EscalationConfig(
            modulation_law=ModulationLaw.BOUNDED_HILL,
            delta_lambda_max=np.full(6, 0.55), delta_kappa_max=np.full(6, 0.45),
            k_sat_lambda=0.45, k_sat_kappa=0.45, hill_n=2.0,
        )),
    ]:
        rows_u = []
        for uv in (0.08, 0.10, 0.20, 0.28):
            ev = [ObservationEvent(0.0, 250.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                   (uv, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
            cfg = SimulationConfig(
                architecture=ArchitectureType.B1, primary=primary_stab,
                baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
                escalation=esc, dt=1.0,
            )
            finals = {}
            max_e = {}
            clips = 0
            for p0_val in (0.0, 0.30, 0.65, 0.90):
                res = run_simulation(EmoState.create(E=[0.20] * 6, B=[0.20] * 6, P=p0_val), ev, duration=250.0, cfg=cfg)
                finals[str(p0_val)] = float(res.final_state.E[0])
                max_e[str(p0_val)] = float(np.max(res.E_hist[:, 0]))
                clips += int(res.diagnostics.clip_events)
            spread = float(max(finals.values()) - min(finals.values()))
            rows_u.append({"u": uv, "final_E_by_P0": finals, "max_E_by_P0": max_e, "spread_at_250s": spread, "clip_events": clips})
        init_p_stability[lname] = rows_u

    # 3. Noise-level sensitivity sweep (sigma in [0.002, 0.005, 0.010, 0.020])
    # Report analytical Cramer-Rao worst/mean 95% CI across noise + empirical check at sigma=0.005 & 0.020 on BOUNDED_HILL_std
    noise_sweep = []
    from experiments.identifiability_analysis import BOUNDS_ORIG
    for sig in (0.002, 0.005, 0.010, 0.020):
        j_o_s = _eval_config_jacobian_opt4(opt4, ModulationLaw.ORIGINAL, NOMINAL_ORIG, 0.35, 0.20, 1.0, noise_sigma=sig)
        j_h_s = _eval_config_jacobian_opt4(opt4, ModulationLaw.BOUNDED_HILL, NOMINAL_STAB, 0.35, 0.20, 1.0, noise_sigma=sig)
        noise_sweep.append({
            "sigma": sig,
            "orig_mean_ci95": float(np.mean(list(j_o_s["relative_95pct_ci_halfwidth_sigma0_01"].values()))),
            "orig_max_ci95": float(max(j_o_s["relative_95pct_ci_halfwidth_sigma0_01"].values())),
            "hill_std_mean_ci95": float(np.mean(list(j_h_s["relative_95pct_ci_halfwidth_sigma0_01"].values()))),
            "hill_std_max_ci95": float(max(j_h_s["relative_95pct_ci_halfwidth_sigma0_01"].values())),
        })
    # Empirical noisy check at sigma=0.020 on Opt4
    rec_orig_020 = _recover_parameters(opt4, NOMINAL_ORIG, BOUNDS_ORIG, ModulationLaw.ORIGINAL, 0.020, (101,))
    rec_hill_020 = _recover_parameters(opt4, NOMINAL_STAB, BOUNDS_STAB, ModulationLaw.BOUNDED_HILL, 0.020, (101,))

    if plot_path is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
        # Panel 1: Stability vs Observability Pareto scatter
        stab_pts = [r for r in sweep_rows if r["law"] == "BOUNDED_HILL"]
        orig_pt = sweep_rows[0]
        for r in stab_pts:
            c = "#27ae60" if r["stable_region"] else "#e67e22"
            m = "o" if r["hill_n"] == 1.0 else "^"
            axes[0].scatter(r["E_star_0_28"], r["cond"], color=c, marker=m, s=55)
        axes[0].scatter(orig_pt["E_star_0_28"], orig_pt["cond"], color="#c0392b", marker="*", s=140, label="ORIGINAL (unstable)")
        axes[0].axvline(0.82, color="gray", linestyle="--", linewidth=1.0, label="Moderate pin limit (0.82)")
        axes[0].set_title("Stability vs. Conditioning Pareto")
        axes[0].set_xlabel("Moderate Equilibrium E*(u=0.28)")
        axes[0].set_ylabel("Opt4 Condition Number cond(J)")
        axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=7)

        # Panel 2: Hill K effect on cliff vs cond (symmetric/increasing K points at gain=(0.55,0.45), n=1)
        k_labels = {"Hill_lowK(0.15,0.15)", "Hill_std(0.55,0.45)_K(0.35,0.20)", "Hill_midK(0.35,0.35)", "Hill_highK(0.55,0.55)", "Hill_veryHighK(0.75,0.75)"}
        k_pts = sorted([r for r in sweep_rows if r["label"] in k_labels], key=lambda r: r["k_kap"])
        k_vals = [r["k_kap"] for r in k_pts]
        ax2b = axes[1].twinx()
        l1 = axes[1].plot(k_vals, [r["cond"] for r in k_pts], "o-", color="#2980b9", label="cond(J)")
        l2 = ax2b.plot(k_vals, [r["E_star_0_28"] for r in k_pts], "s--", color="#27ae60", label="E*(0.28)")
        axes[1].set_title("Effect of Half-Saturation K (n=1)")
        axes[1].set_xlabel("K_sat (kappa)"); axes[1].set_ylabel("cond(J)", color="#2980b9")
        ax2b.set_ylabel("E*(0.28)", color="#27ae60")
        lines = l1 + l2
        axes[1].legend(lines, [ln.get_label() for ln in lines], fontsize=7, loc="center right")
        axes[1].grid(True, alpha=0.3)

        # Panel 3: Noise level vs max 95% CI across ORIGINAL vs BOUNDED_HILL
        sigs = [r["sigma"] for r in noise_sweep]
        axes[2].plot(sigs, [r["orig_max_ci95"] * 100 for r in noise_sweep], "o-", color="#2980b9", label="ORIGINAL max CI95")
        axes[2].plot(sigs, [r["hill_std_max_ci95"] * 100 for r in noise_sweep], "s-", color="#27ae60", label="BOUNDED_HILL max CI95")
        axes[2].axhline(50.0, color="#c0392b", linestyle=":", label="50% precision threshold")
        axes[2].set_title("Observability Scaling with Noise")
        axes[2].set_xlabel("Observation noise sigma"); axes[2].set_ylabel("Worst-param 95% CI half-width (%)")
        axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=7)

        fig.tight_layout()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)

    return {
        "runtime_seconds": float(time.perf_counter() - t0),
        "sweep_rows": sweep_rows,
        "initial_p_stability": init_p_stability,
        "noise_sweep": noise_sweep,
        "empirical_sigma_0_020_check": {"ORIGINAL": rec_orig_020, "BOUNDED_HILL_std": rec_hill_020},
    }


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    out_json = root / "results" / "metrics" / "d003_exp_b_stability_surface.json"
    out_plot = root / "results" / "plots" / "d003_exp_b_stability_surface.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    res = run_experiment_b(plot_path=out_plot)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp B completed in {res['runtime_seconds']:.2f}s -> {out_json}")
    for r in res["sweep_rows"]:
        print(
            f"  {r['label']:36s} | stable={str(r['stable_region']):5s} | E*(.28)={r['E_star_0_28']:.4f} "
            f"| dE(.10)={r['cliff_delta_0_10']:.4f} | maxG={r['max_gain_P1']:.2f}x | cond={r['cond']:6.1f} | maxCI={r['max_ci95_0_01']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()