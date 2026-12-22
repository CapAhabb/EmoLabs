"""Directive 003 — Experiment D: Separating Structural, Local, Practical Identifiability & Numerical Conditioning."""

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
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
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
    _baseline_single_protocol,
)
from experiments.d003_exp_a_initial_conditions import _joint_jacobian, _with_initial_p
from experiments.d003_exp_c_protocol_opt import _jac, _sim, build_extended_zero_oracle_library


def _multistart_noiseless_check(
    label: str,
    protos: list[ExcitationProtocol],
    true_theta: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    law: ModulationLaw,
    k_lam: float,
    k_kap: float,
    hill_n: float,
    seeds: tuple[int, ...] = (11, 22, 33, 44),
) -> dict:
    """Test non-local (multi-start) noiseless parameter recovery from far initial guesses [0.35x, 2.2x]."""
    clean_obs = [_sim(p, true_theta, law, k_lam, k_kap, hill_n) for p in protos]
    lb, ub = bounds
    rel_errs = []
    rmses = []
    n_converged = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        scale = rng.uniform(0.40, 2.10, size=true_theta.size)
        x0 = np.clip(true_theta * scale, lb * 1.02, ub * 0.98)

        def res_fn(x: np.ndarray) -> np.ndarray:
            return np.concatenate([_sim(pr, x, law, k_lam, k_kap, hill_n) - y for pr, y in zip(protos, clean_obs)])

        opt = least_squares(res_fn, x0, bounds=(lb, ub), max_nfev=15, xtol=1e-4, ftol=1e-4)
        re = np.abs(opt.x - true_theta) / true_theta
        rel_errs.append(re)
        rmse = float(np.sqrt(np.mean(opt.fun ** 2)))
        rmses.append(rmse)
        if float(np.max(re)) < 0.05:
            n_converged += 1

    arr = np.vstack(rel_errs)
    return {
        "label": label,
        "n_starts": len(seeds),
        "n_converged_lt_5pct": n_converged,
        "mean_rel_error": float(np.mean(arr)),
        "max_rel_error": float(np.max(arr)),
        "max_traj_rmse": float(np.max(rmses)),
        "per_param_max_rel_error": [float(x) for x in np.max(arr, axis=0)],
    }


def run_experiment_d(plot_path: pathlib.Path | None = None) -> dict:
    t0 = time.perf_counter()
    p0 = _baseline_single_protocol()
    full_lib = build_excitation_library()
    opt4_map = {p.protocol_id: p for p in full_lib}
    opt4 = [opt4_map["P1_BRIEF_HIGH"], opt4_map["P4_VARIABLE_AMPLITUDE"], opt4_map["P5_ESCALATION_RECOVERY"], opt4_map["P6_INITIAL_P_VARIATION"]]

    zero_lib = build_extended_zero_oracle_library()
    zmap = {p.protocol_id: p for p in zero_lib}
    z_eopt4 = [zmap["P2_SUSTAINED_MODERATE"], zmap["P4_VARIABLE_AMPLITUDE"], zmap["P8_PRIMED_PROBE"], zmap["P10_DESCENDING_STAIRCASE"]]

    # 1. Exact Structural Rank Deficiency Example: Sub-threshold excitation (u=0.06 -> R+ < theta_rel everywhere)
    sub_thresh = ExcitationProtocol(
        protocol_id="SUB_THRESHOLD_U06",
        name="Strictly sub-threshold step",
        purpose="Demonstrate regime-dependent rank deficiency when R+ never crosses theta_rel.",
        initial_state=EmoState.create(E=[0.20] * 6, B=[0.20] * 6, P=0.0),
        events=[ObservationEvent(0.0, 60.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                 (0.06, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)],
        duration=100.0,
        sample_times=[float(t) for t in range(0, 101, 4)],
    )
    J_sub_orig = _jac(sub_thresh, NOMINAL_ORIG, ModulationLaw.ORIGINAL, 0.35, 0.20, 1.0)
    J_sub_hill = _jac(sub_thresh, NOMINAL_STAB, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0)

    # 2. Local Rank across 5 diverse points in parameter space Theta on ZeroOracle_Eopt4 (BOUNDED_HILL n=2, K=0.45)
    test_points = {
        "nominal": np.array([0.05, 0.30, 0.07, 0.005, 0.30, 0.55, 0.45]),
        "low_escalation": np.array([0.05, 0.30, 0.02, 0.015, 0.45, 0.35, 0.25]),
        "high_escalation": np.array([0.04, 0.40, 0.14, 0.002, 0.20, 0.70, 0.65]),
        "fast_primary": np.array([0.12, 0.50, 0.08, 0.006, 0.30, 0.55, 0.45]),
        "high_threshold": np.array([0.05, 0.25, 0.09, 0.004, 0.55, 0.50, 0.40]),
    }
    local_rank_sweep = {}
    for pt_name, th_pt in test_points.items():
        Jp = np.vstack([_jac(p, th_pt, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0) for p in z_eopt4])
        local_rank_sweep[pt_name] = _analyze_jacobian(Jp, PARAM_NAMES_STAB)

    # 3. Multi-start noiseless non-local identifiability tests
    multistart = {
        "P0_Orig_Noiseless": _multistart_noiseless_check(
            "P0_Orig_Noiseless", [p0], NOMINAL_ORIG, BOUNDS_ORIG, ModulationLaw.ORIGINAL, 0.35, 0.20, 1.0, seeds=(11, 22, 33, 44)
        ),
        "Opt4_Orig_KnownP6_Noiseless": _multistart_noiseless_check(
            "Opt4_Orig_KnownP6_Noiseless", opt4, NOMINAL_ORIG, BOUNDS_ORIG, ModulationLaw.ORIGINAL, 0.35, 0.20, 1.0, seeds=(11, 22, 33)
        ),
        "ZeroOracle_HillN2K45_Noiseless": _multistart_noiseless_check(
            "ZeroOracle_HillN2K45_Noiseless", z_eopt4, NOMINAL_STAB, BOUNDS_STAB, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0, seeds=(11, 22, 33, 44)
        ),
    }

    # 4. Numerical conditioning vs finite-difference step eps in {1e-2, 1e-4, 1e-6} (proves SVD isn't numerical noise)
    cond_stability = {}
    for eps_val in (1e-2, 1e-4, 1e-6):
        J_blocks = []
        for pr in z_eopt4:
            obs0 = _sim(pr, NOMINAL_STAB, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0)
            Jp = np.zeros((obs0.size, 7))
            for j in range(7):
                step = NOMINAL_STAB[j] * eps_val
                tp = NOMINAL_STAB.copy(); tp[j] += step
                tm = NOMINAL_STAB.copy(); tm[j] -= step
                Jp[:, j] = ((_sim(pr, tp, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0)
                             - _sim(pr, tm, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0)) / (2.0 * step)) * NOMINAL_STAB[j]
            J_blocks.append(Jp)
        a = _analyze_jacobian(np.vstack(J_blocks), PARAM_NAMES_STAB)
        cond_stability[f"eps_{eps_val:.0e}"] = {"cond": a["condition_number"], "smin": a["sigma_min"], "rank": a["rank"]}

    # 5. Summary hierarchy comparison across all 4 identifiability regimes
    J_p0_orig = _jac(p0, NOMINAL_ORIG, ModulationLaw.ORIGINAL, 0.35, 0.20, 1.0)
    J_opt4_joint8 = _joint_jacobian(opt4, NOMINAL_ORIG, [0.0, 0.0, 0.0, 0.65], [3], ModulationLaw.ORIGINAL)
    J_zeopt4_h2 = np.vstack([_jac(p, NOMINAL_STAB, ModulationLaw.BOUNDED_HILL, 0.45, 0.45, 2.0) for p in z_eopt4])

    regime_spectra = {
        "SubThreshold_U06_Orig": _analyze_jacobian(J_sub_orig, PARAM_NAMES_ORIG),
        "SubThreshold_U06_HillN2": _analyze_jacobian(J_sub_hill, PARAM_NAMES_STAB),
        "P0_Single_Orig": _analyze_jacobian(J_p0_orig, PARAM_NAMES_ORIG),
        "Opt4_Joint8_UnknownP6_Orig": _analyze_jacobian(J_opt4_joint8, [*PARAM_NAMES_ORIG, "P0_P6"]),
        "ZeroOracle_Eopt4_HillN2K45": _analyze_jacobian(J_zeopt4_h2, PARAM_NAMES_STAB),
    }

    if plot_path is not None:
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
        # Panel 1: Normalized Singular Value Spectra (log scale) separating structural rank loss vs conditioning
        for name, col, mrk in [
            ("SubThreshold_U06_Orig", "#c0392b", "x"),
            ("P0_Single_Orig", "#e67e22", "o"),
            ("Opt4_Joint8_UnknownP6_Orig", "#8e44ad", "^"),
            ("ZeroOracle_Eopt4_HillN2K45", "#27ae60", "s"),
        ]:
            sv = np.array(regime_spectra[name]["singular_values"])
            sv_norm = sv / max(sv[0], 1e-15)
            axes[0].plot(np.arange(1, len(sv_norm) + 1), np.maximum(sv_norm, 1e-16), marker=mrk, color=col, label=name)
        axes[0].set_yscale("log")
        axes[0].axhline(1e-10, color="gray", linestyle="--", label="Rank cutoff (1e-10)")
        axes[0].set_title("Normalized Singular Value Spectrum")
        axes[0].set_xlabel("Singular mode index"); axes[0].set_ylabel("sigma_k / sigma_1 (log)")
        axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=7)

        # Panel 2: Local conditioning across 5 points in parameter space Theta (ZeroOracle_Eopt4 Hill n=2)
        pts = list(local_rank_sweep.keys())
        conds = [local_rank_sweep[k]["condition_number"] for k in pts]
        axes[1].bar(pts, conds, color="#2980b9")
        axes[1].tick_params(axis="x", rotation=22, labelsize=8)
        axes[1].set_title("Local Conditioning Across Theta (ZeroOracle)")
        axes[1].set_ylabel("cond(J)")
        axes[1].grid(True, axis="y", alpha=0.3)

        # Panel 3: Multi-start noiseless global recovery errors (far initial guesses [0.4x, 2.1x])
        m_keys = list(multistart.keys())
        m_lbls = ["P0\n(Orig)", "Opt4 Known P6\n(Orig)", "ZeroOracle\n(Hill n=2)"]
        mean_ms = [multistart[k]["mean_rel_error"] * 100 for k in m_keys]
        max_ms = [multistart[k]["max_rel_error"] * 100 for k in m_keys]
        xm = np.arange(len(m_keys))
        axes[2].bar(xm - 0.18, mean_ms, width=0.35, color="#3498db", label="Mean error across starts")
        axes[2].bar(xm + 0.18, max_ms, width=0.35, color="#c0392b", label="Worst-param error")
        axes[2].set_xticks(xm); axes[2].set_xticklabels(m_lbls, fontsize=8)
        axes[2].set_title("Noiseless Multi-Start Recovery (0.4x-2.1x init)")
        axes[2].set_ylabel("Relative Error (%)")
        axes[2].grid(True, axis="y", alpha=0.3); axes[2].legend(fontsize=8)

        fig.tight_layout()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)

    return {
        "runtime_seconds": float(time.perf_counter() - t0),
        "regime_spectra": regime_spectra,
        "local_rank_sweep_theta": local_rank_sweep,
        "multistart_noiseless": multistart,
        "fd_step_conditioning_stability": cond_stability,
    }


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    out_json = root / "results" / "metrics" / "d003_exp_d_identifiability_levels.json"
    out_plot = root / "results" / "plots" / "d003_exp_d_identifiability_levels.png"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    res = run_experiment_d(plot_path=out_plot)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Exp D completed in {res['runtime_seconds']:.2f}s -> {out_json}")
    print("=== REGIME SPECTRA ===")
    for k, m in res["regime_spectra"].items():
        print(f"  {k:28s} | rank={m['rank']}/{len(m['singular_values'])} | cond={m['condition_number']:.2e} | smin={m['sigma_min']:.3e}")
    print("=== MULTISTART NOISELESS ===")
    for k, v in res["multistart_noiseless"].items():
        print(f"  {k:32s} | conv={v['n_converged_lt_5pct']}/{v['n_starts']} | mean={v['mean_rel_error']*100:.2f}% | max={v['max_rel_error']*100:.2f}%")
    print("=== LOCAL RANK SWEEP THETA ===")
    for k, m in res["local_rank_sweep_theta"].items():
        print(f"  {k:18s} | rank={m['rank']}/7 | cond={m['condition_number']:.2f} | col={m['n_collinear_gt_0_85']}")


if __name__ == "__main__":
    main()