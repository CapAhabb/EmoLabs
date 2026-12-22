"""Critical experiment: identical instantaneous (E(t0), B(t0)) with divergent prior histories."""

from __future__ import annotations

import pathlib
import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from emo_ai.state import ArchitectureType, EmoState, convert_state_for_arch
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig
from emo_ai.integration import IntegrationMethod
from emo_ai.simulation import SimulationConfig, run_simulation


def _calibrate_subject_a_impulse(
    target_E0: float,
    arch: ArchitectureType,
    primary: PrimaryConfig,
    esc: EscalationConfig,
    pulse_dur: float = 10.0,
) -> float:
    """Find impulse amplitude a_A so Subject A's brief single pulse lands exactly at target_E0."""
    init = convert_state_for_arch(EmoState.create(E=[0.20] * 6, B=[0.20] * 6), arch, p_policy="broadcast")
    cfg = SimulationConfig(
        architecture=arch, primary=primary, escalation=esc,
        integration_method=IntegrationMethod.RK4, dt=0.25,
    )

    def err(amp: float) -> float:
        ev = [ObservationEvent(0.0, pulse_dur, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                               (amp, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
        res = run_simulation(init, ev, duration=pulse_dur, cfg=cfg)
        return float(res.final_state.E[0]) - target_E0

    return float(brentq(err, 0.01, 1.0, xtol=1e-7))


def run_history_divergence_experiment(plot_path: pathlib.Path | None = None) -> dict:
    """Construct Subject A (short intense) vs. Subject B (repeated prolonged) reaching identical E(t0), B(t0)."""
    primary = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.35))
    esc = EscalationConfig(
        alpha_up=0.06,
        alpha_down=0.004,
        alpha_down_mode1=0.0025,
        theta_rel=np.full(6, 0.25),
        power_p=1.2,
        shock_eta=0.15,
        coincidence_gamma=0.0,
        mod_lambda=np.full(6, 2.5),
        mod_kappa=np.full(6, 1.8),
        theta_on=0.45,
        theta_off=0.18,
        theta_crit=0.85,
        dwell_enter=3.0,
        dwell_exit=8.0,
        mode1_lambda_scale=0.60,
        mode1_kappa_scale=1.35,
    )
    init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6)

    # Subject B: 5 moderate pulses (t=[0,12], [28,40], [56,68], [84,96], [112,124]) followed by 12s settle (t=136s)
    events_B_hist = [
        ObservationEvent(float(k * 28), float(k * 28 + 12), SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.45, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
        for k in range(5)
    ]
    t_B_end = 136.0

    # Follow-up test after checkpoint t0: 40s quiet decay, then a new moderate probe pulse [40, 52], then 80s recovery
    probe_events = [
        ObservationEvent(40.0, 52.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.45, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
    ]

    comparison = {}
    plot_curves = {}

    for arch in (ArchitectureType.A, ArchitectureType.B1, ArchitectureType.B2, ArchitectureType.B3, ArchitectureType.C):
        init_arch = convert_state_for_arch(init, arch, p_policy="broadcast")
        cfg = SimulationConfig(
            architecture=arch, primary=primary, escalation=esc,
            integration_method=IntegrationMethod.RK4, dt=0.25,
        )
        res_B_hist = run_simulation(init_arch, events_B_hist, duration=t_B_end, cfg=cfg)
        state_B_t0 = res_B_hist.final_state
        target_E0 = float(state_B_t0.E[0])

        # Calibrate Subject A single pulse (10s) to hit the EXACT same E_+X(t0)
        amp_A = _calibrate_subject_a_impulse(target_E0, arch, primary, esc, pulse_dur=10.0)
        events_A_hist = [
            ObservationEvent(0.0, 10.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                             (amp_A, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)
        ]
        res_A_hist = run_simulation(init_arch, events_A_hist, duration=10.0, cfg=cfg)
        state_A_t0 = res_A_hist.final_state

        # Verify checkpoint match in primary state and baseline
        checkpoint_diff_E = float(np.max(np.abs(state_A_t0.E - state_B_t0.E)))
        checkpoint_diff_B = float(np.max(np.abs(state_A_t0.B - state_B_t0.B)))

        # Identical future inputs starting from checkpoint t0
        fut_A = run_simulation(state_A_t0, probe_events, duration=120.0, cfg=cfg)
        fut_B = run_simulation(state_B_t0, probe_events, duration=120.0, cfg=cfg)

        # Measure divergence in decay (t=0..40) and probe reactivity (t=40..52)
        idx_40 = int(np.argmin(np.abs(fut_A.t_hist - 40.0)))
        decay_diff_at_40 = float(fut_B.E_hist[idx_40, 0] - fut_A.E_hist[idx_40, 0])
        probe_peak_A = float(np.max(fut_A.E_hist[idx_40:, 0]))
        probe_peak_B = float(np.max(fut_B.E_hist[idx_40:, 0]))
        max_trajectory_diff = float(np.max(np.abs(fut_B.E_hist[:, 0] - fut_A.E_hist[:, 0])))

        comparison[arch.value] = {
            "E_at_t0": target_E0,
            "B_at_t0": float(state_B_t0.B[0]),
            "checkpoint_max_diff_E": checkpoint_diff_E,
            "checkpoint_max_diff_B": checkpoint_diff_B,
            "P_A_at_t0": [float(x) for x in state_A_t0.P],
            "P_B_at_t0": [float(x) for x in state_B_t0.P],
            "mode_A_at_t0": state_A_t0.mode,
            "mode_B_at_t0": state_B_t0.mode,
            "E_A_after_40s_decay": float(fut_A.E_hist[idx_40, 0]),
            "E_B_after_40s_decay": float(fut_B.E_hist[idx_40, 0]),
            "decay_divergence_at_40s": decay_diff_at_40,
            "probe_peak_A": probe_peak_A,
            "probe_peak_B": probe_peak_B,
            "probe_peak_divergence": probe_peak_B - probe_peak_A,
            "max_future_trajectory_divergence": max_trajectory_diff,
            "final_E_diff_at_120s": float(fut_B.E_hist[-1, 0] - fut_A.E_hist[-1, 0]),
        }
        if arch in (ArchitectureType.A, ArchitectureType.B1, ArchitectureType.C):
            plot_curves[arch.value] = (fut_A.t_hist, fut_A.E_hist[:, 0], fut_B.E_hist[:, 0], fut_A.P_hist[:, 0], fut_B.P_hist[:, 0])

    # Escalation component ablations on B1
    ablations = {}
    for name, kw in [
        ("full_B1", {}),
        ("no_threshold", {"use_threshold": False}),
        ("no_shock", {"use_shock": False}),
        ("no_coincidence", {"use_coincidence": False}),
        ("prolonged_moderate_check", {}),
    ]:
        esc_abl = EscalationConfig(
            alpha_up=0.06, alpha_down=0.004, theta_rel=np.full(6, 0.25),
            power_p=1.2, shock_eta=0.15, coincidence_gamma=0.25,
            mod_lambda=np.full(6, 2.5), mod_kappa=np.full(6, 1.8), **kw,
        )
        cfg_abl = SimulationConfig(architecture=ArchitectureType.B1, primary=primary, escalation=esc_abl, dt=0.5)
        if name == "prolonged_moderate_check":
            ev_abl = [ObservationEvent(0.0, 120.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                                       (0.25, 0.0, 0.0, 0.0, 0.0, 0.0), corroborated=True)]
            res_abl = run_simulation(init, ev_abl, duration=120.0, cfg=cfg_abl)
        else:
            res_abl = run_simulation(init, events_B_hist, duration=t_B_end, cfg=cfg_abl)
        ablations[name] = {
            "max_E_posX": float(np.max(res_abl.E_hist[:, 0])),
            "final_P": float(res_abl.P_hist[-1, 0]),
            "max_P": float(np.max(res_abl.P_hist[:, 0])),
        }

    if plot_path is not None:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
        for ax, arch_key in zip(axes, ("A", "B1", "C")):
            t_arr, eA, eB, pA, pB = plot_curves[arch_key]
            ax.plot(t_arr, eA, label="Subject A: E_+X (brief)", linestyle="--", linewidth=2)
            ax.plot(t_arr, eB, label="Subject B: E_+X (repeated)", linewidth=2)
            if arch_key != "A":
                ax.plot(t_arr, pB, label="Subject B: P (escalation)", linestyle=":", alpha=0.8)
            ax.set_title(f"Architecture {arch_key}")
            ax.set_xlabel("Time after checkpoint (s)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        axes[0].set_ylabel("Activation / Escalation [0, 1]")
        fig.suptitle("Critical Experiment: Identical (E(t0), B(t0)), Divergent Prior History")
        fig.tight_layout()
        fig.savefig(plot_path, dpi=140)
        plt.close(fig)

    return {"subject_a_vs_b": comparison, "b1_drive_ablations": ablations}