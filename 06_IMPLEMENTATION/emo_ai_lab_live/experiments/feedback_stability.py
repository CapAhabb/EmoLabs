"""Directive 002 — Investigation A: Causal ablations and stabilization of E <-> P feedback."""

from __future__ import annotations

import pathlib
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


def _steady_state_fixed_point(
    u_val: float,
    primary: PrimaryConfig,
    esc: EscalationConfig,
    B_val: float = 0.20,
) -> tuple[float, float, float]:
    """Solve coupled steady state (E*, P*) under constant stimulus u_val on +X with B fixed."""
    u_vec = np.array([u_val, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    B_vec = np.full(6, B_val, dtype=np.float64)

    def residual(P_val: float) -> float:
        P_arr = np.array([P_val], dtype=np.float64)
        lam, kap, _, _ = compute_modulated_primary_params(primary, B_vec, P_arr, ArchitectureType.B1, 0, esc)
        lam0 = float(lam[0])
        kap0 = float(kap[0])
        E_star = (lam0 * B_val + kap0 * u_val) / (lam0 + kap0 * u_val)
        R_pos = max(0.0, (E_star - B_val) / (1.0 - B_val))
        drive = 0.0
        if esc.use_r_feedback:
            thresh = float(esc.theta_rel[0]) if esc.use_threshold else 0.0
            exc = max(0.0, R_pos - thresh)
            if exc > 0.0:
                drive += float(esc.weights[0]) * (exc ** esc.power_p)
        if esc.use_shock:
            drive += esc.shock_eta * u_val
        P_rhs = (esc.alpha_up * drive) / (esc.alpha_up * drive + esc.alpha_down)
        return P_rhs - P_val

    P_star = float(brentq(residual, 0.0, 1.0 - 1e-12, xtol=1e-9))
    lam, kap, _, _ = compute_modulated_primary_params(primary, B_vec, np.array([P_star]), ArchitectureType.B1, 0, esc)
    E_star = float((lam[0] * B_val + kap[0] * u_val) / (lam[0] + kap[0] * u_val))
    gain_ratio = float((kap[0] / lam[0]) / (primary.kappa_0[0] / primary.lambda_0[0]))
    return E_star, P_star, gain_ratio


def _run_probe(primary: PrimaryConfig, esc: EscalationConfig, baseline_policy: BaselinePolicy) -> dict:
    init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6)
    base_cfg = BaselineConfig(policy=baseline_policy)
    # 1) Prolonged moderate (u=0.28 for 300s) + 200s recovery
    ev_mod = [ObservationEvent(0.0, 300.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                               (0.28, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
    res_mod = run_simulation(
        init, ev_mod, duration=500.0,
        cfg=SimulationConfig(
            architecture=ArchitectureType.B1, primary=primary, baseline=base_cfg,
            escalation=esc, integration_method=IntegrationMethod.RK4, dt=1.0,
        ),
    )
    # 2) Repeated pulses [0,12], [28,40], [56,68], [84,96], [112,124] + 120s recovery
    ev_rep = [
        ObservationEvent(float(k * 28), float(k * 28 + 12), SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.45, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
        for k in range(5)
    ]
    res_rep = run_simulation(
        init, ev_rep, duration=240.0,
        cfg=SimulationConfig(
            architecture=ArchitectureType.B1, primary=primary, baseline=base_cfg,
            escalation=esc, integration_method=IntegrationMethod.RK4, dt=1.0,
        ),
    )
    # 3) History divergence test: identical E(t0) from single short pulse vs repeated pulses
    state_B = run_simulation(
        init, ev_rep, duration=136.0,
        cfg=SimulationConfig(architecture=ArchitectureType.B1, primary=primary, baseline=base_cfg, escalation=esc, dt=0.5),
    ).final_state
    target_E0 = float(state_B.E[0])

    def _err(amp: float) -> float:
        r = run_simulation(
            init,
            [ObservationEvent(0.0, 10.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (amp, 0, 0, 0, 0, 0), corroborated=True)],
            duration=10.0,
            cfg=SimulationConfig(architecture=ArchitectureType.B1, primary=primary, baseline=base_cfg, escalation=esc, dt=0.5),
        )
        return float(r.final_state.E[0]) - target_E0

    if _err(0.01) * _err(1.0) <= 0.0:
        amp_A = float(brentq(_err, 0.01, 1.0, xtol=1e-6))
        state_A = run_simulation(
            init,
            [ObservationEvent(0.0, 10.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (amp_A, 0, 0, 0, 0, 0), corroborated=True)],
            duration=10.0,
            cfg=SimulationConfig(architecture=ArchitectureType.B1, primary=primary, baseline=base_cfg, escalation=esc, dt=0.5),
        ).final_state
        probe_ev = [ObservationEvent(40.0, 52.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR, (0.45, 0, 0, 0, 0, 0), corroborated=True)]
        fut_A = run_simulation(state_A, probe_ev, duration=100.0, cfg=SimulationConfig(architecture=ArchitectureType.B1, primary=primary, baseline=base_cfg, escalation=esc, dt=0.5))
        fut_B = run_simulation(state_B, probe_ev, duration=100.0, cfg=SimulationConfig(architecture=ArchitectureType.B1, primary=primary, baseline=base_cfg, escalation=esc, dt=0.5))
        hist_div = float(np.max(np.abs(fut_B.E_hist[:, 0] - fut_A.E_hist[:, 0])))
    else:
        hist_div = float("nan")

    E_ss, P_ss, gain_ss = _steady_state_fixed_point(0.28, primary, esc)
    lam_maxP, kap_maxP, _, _ = compute_modulated_primary_params(primary, np.full(6, 0.2), np.array([1.0]), ArchitectureType.B1, 0, esc)
    max_gain_amp = float((kap_maxP[0] / lam_maxP[0]) / (primary.kappa_0[0] / primary.lambda_0[0]))

    # Time for E to recover halfway back toward B after t=300 in moderate run
    e_tail = res_mod.E_hist[300:, 0]
    b_tail = res_mod.B_hist[300:, 0]
    half_target = 0.5 * (e_tail[0] + b_tail[0])
    below_half = np.where(e_tail <= half_target)[0]
    t_half_E = float(below_half[0]) if len(below_half) > 0 else float("inf")

    return {
        "E_steady_0_28_frozenB": E_ss,
        "P_steady_0_28_frozenB": P_ss,
        "gain_ratio_at_steady": gain_ss,
        "max_gain_ratio_at_P1": max_gain_amp,
        "prolonged_max_E": float(np.max(res_mod.E_hist[:301, 0])),
        "prolonged_E_at_300s": float(res_mod.E_hist[300, 0]),
        "prolonged_max_P": float(np.max(res_mod.P_hist[:301, 0])),
        "prolonged_final_E_at_500s": float(res_mod.E_hist[-1, 0]),
        "prolonged_final_P_at_500s": float(res_mod.P_hist[-1, 0]),
        "recovery_half_time_E_sec": t_half_E,
        "repeated_max_P": float(np.max(res_rep.P_hist[:, 0])),
        "history_divergence_preserved": hist_div,
        "clip_events": int(res_mod.diagnostics.clip_events + res_rep.diagnostics.clip_events),
        "_t_mod": res_mod.t_hist,
        "_E_mod": res_mod.E_hist[:, 0],
        "_P_mod": res_mod.P_hist[:, 0],
    }


def run_feedback_stability_investigation(plot_path: pathlib.Path | None = None) -> dict:
    primary = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.20))

    # 1. Causal ablations on ORIGINAL modulation (with frozen baseline to isolate pure E<->P)
    causal_specs = {
        "orig_full": EscalationConfig(modulation_law=ModulationLaw.ORIGINAL),
        "ablate_kappa_mod_off": EscalationConfig(modulation_law=ModulationLaw.ORIGINAL, mod_kappa=np.zeros(6)),
        "ablate_lambda_mod_off": EscalationConfig(modulation_law=ModulationLaw.ORIGINAL, mod_lambda=np.zeros(6)),
        "ablate_alpha_up_halved": EscalationConfig(modulation_law=ModulationLaw.ORIGINAL, alpha_up=0.04),
        "ablate_alpha_down_doubled": EscalationConfig(modulation_law=ModulationLaw.ORIGINAL, alpha_down=0.010),
        "ablate_r_feedback_off": EscalationConfig(modulation_law=ModulationLaw.ORIGINAL, use_r_feedback=False),
    }
    causal_results = {}
    for name, esc in causal_specs.items():
        r = _run_probe(primary, esc, BaselinePolicy.FROZEN)
        causal_results[name] = {k: v for k, v in r.items() if not k.startswith("_")}

    # 2. Candidate stabilized modulation laws (tested both Frozen-B and Gated-EMA-B)
    candidate_specs = {
        "M0_original": EscalationConfig(modulation_law=ModulationLaw.ORIGINAL),
        "M1_michaelis_menten_damped": EscalationConfig(
            modulation_law=ModulationLaw.MICHAELIS_MENTEN,
            mod_lambda=np.full(6, 1.2),
            mod_kappa=np.full(6, 0.45),
            k_sat_lambda=0.35,
            k_sat_kappa=0.25,
        ),
        "M2_exp_saturating_damped": EscalationConfig(
            modulation_law=ModulationLaw.EXP_SATURATING,
            mod_lambda=np.full(6, 1.2),
            mod_kappa=np.full(6, 0.45),
            k_sat_lambda=0.35,
            k_sat_kappa=0.25,
        ),
        "M3_bounded_hill": EscalationConfig(
            modulation_law=ModulationLaw.BOUNDED_HILL,
            delta_lambda_max=np.full(6, 0.55),   # at most ~2.2x slower recovery
            delta_kappa_max=np.full(6, 0.45),    # at most +45% sensitivity boost
            k_sat_lambda=0.35,
            k_sat_kappa=0.20,
        ),
        "M4_bounded_hill_inertia_only": EscalationConfig(
            modulation_law=ModulationLaw.BOUNDED_HILL,
            delta_lambda_max=np.full(6, 0.65),
            delta_kappa_max=np.full(6, 0.0),     # persistence/decay modulation without steady-state sensitivity inflation
            k_sat_lambda=0.30,
            k_sat_kappa=0.25,
        ),
    }

    candidate_frozen_B = {}
    candidate_gated_B = {}
    plot_series = {}
    for name, esc in candidate_specs.items():
        rf = _run_probe(primary, esc, BaselinePolicy.FROZEN)
        rg = _run_probe(primary, esc, BaselinePolicy.GATED_SLOW_EMA)
        plot_series[name] = (rf["_t_mod"], rf["_E_mod"], rf["_P_mod"])
        candidate_frozen_B[name] = {k: v for k, v in rf.items() if not k.startswith("_")}
        candidate_gated_B[name] = {k: v for k, v in rg.items() if not k.startswith("_")}

    # 3. Dose-response curve: equilibrium E*(u) across u in [0.05..0.90]
    u_grid = [0.05, 0.10, 0.20, 0.28, 0.40, 0.60, 0.85]
    dose_response = {}
    for name in ("M0_original", "M1_michaelis_menten_damped", "M2_exp_saturating_damped", "M3_bounded_hill", "M4_bounded_hill_inertia_only"):
        esc = candidate_specs[name]
        rows = []
        for uv in u_grid:
            ess, pss, gr = _steady_state_fixed_point(uv, primary, esc)
            # Compare against unescalated A equilibrium
            ess_A = (0.05 * 0.20 + 0.20 * uv) / (0.05 + 0.20 * uv)
            rows.append({"u": uv, "E_star_A": ess_A, "E_star": ess, "P_star": pss, "gain_ratio": gr})
        dose_response[name] = rows

    if plot_path is not None:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        for name, (t_arr, e_arr, p_arr) in plot_series.items():
            axes[0].plot(t_arr, e_arr, label=name, linewidth=1.8)
            axes[1].plot(t_arr, p_arr, label=name, linewidth=1.8)
        axes[0].set_title("Prolonged Moderate Input (u=0.28, 300s) + Recovery")
        axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Primary E_+X(t)")
        axes[0].axhline(0.6226, color="gray", linestyle="--", linewidth=1, label="Arch A steady state (0.623)")
        axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=7)

        axes[1].set_title("Escalation Pressure P(t)")
        axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("P(t)")
        axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=7)

        for name, rows in dose_response.items():
            axes[2].plot([r["u"] for r in rows], [r["E_star"] for r in rows], marker="o", markersize=3, label=name)
        axes[2].plot(u_grid, [dose_response["M0_original"][i]["E_star_A"] for i in range(len(u_grid))],
                     "k--", linewidth=1.2, label="Arch A (no escalation)")
        axes[2].set_title("Steady-State Equilibrium E*(u)")
        axes[2].set_xlabel("Constant stimulus u"); axes[2].set_ylabel("Equilibrium E*")
        axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=7)

        fig.tight_layout()
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)

    return {
        "causal_ablations_frozen_B": causal_results,
        "candidates_frozen_B": candidate_frozen_B,
        "candidates_gated_B": candidate_gated_B,
        "dose_response_equilibria": dose_response,
    }