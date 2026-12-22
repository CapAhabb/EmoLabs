"""Numerical integration accuracy, timestep convergence, and stiffness analysis."""

from __future__ import annotations

import numpy as np

from emo_ai.state import ArchitectureType, EmoState
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig, ModulationLaw
from emo_ai.integration import IntegrationMethod
from emo_ai.simulation import SimulationConfig, run_simulation


def run_timestep_analysis() -> dict:
    init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6)
    events = [
        ObservationEvent(0.0, 20.0, SourceType.EXTERNAL_OBSERVED, EvidenceType.SENSOR,
                         (0.85, 0.35, 0.0, 0.0, 0.0, 0.0), corroborated=True)
    ]
    duration = 60.0

    # Benchmark 1: Standard regime (Arch B1, lambda=0.05) across dt in {1.0, 0.1, 0.01}
    std_primary = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.25))
    std_esc = EscalationConfig(modulation_law=ModulationLaw.ORIGINAL)  # preserve historical reference series
    ref_res = run_simulation(
        init, events, duration,
        SimulationConfig(
            architecture=ArchitectureType.B1, primary=std_primary, escalation=std_esc,
            dt=0.01, integration_method=IntegrationMethod.RK45,
        ),
    )

    standard_table = []
    for dt in (1.0, 0.1, 0.01):
        for method in (IntegrationMethod.EULER, IntegrationMethod.RK4, IntegrationMethod.EXACT, IntegrationMethod.RK45):
            res = run_simulation(
                init, events, duration,
                SimulationConfig(
                    architecture=ArchitectureType.B1, primary=std_primary, escalation=std_esc,
                    dt=dt, integration_method=method,
                ),
            )
            # Align common evaluation grid at 1.0s intervals
            ref_idx = [int(np.argmin(np.abs(ref_res.t_hist - k))) for k in range(int(duration) + 1)]
            cur_idx = [int(np.argmin(np.abs(res.t_hist - k))) for k in range(int(duration) + 1)]
            e_diff = np.abs(res.E_hist[cur_idx] - ref_res.E_hist[ref_idx])
            p_diff = np.abs(res.P_hist[cur_idx] - ref_res.P_hist[ref_idx])
            standard_table.append({
                "dt": dt,
                "method": method.value,
                "max_E_err": float(np.max(e_diff)),
                "final_E_err": float(np.max(e_diff[-1])),
                "max_P_err": float(np.max(p_diff)),
                "clip_events": res.diagnostics.clip_events,
                "wall_time_sec": res.wall_time_sec,
            })

    # Benchmark 2: Stiff multiscale regime (fast lambda_0=2.5 vs slow alpha_down=0.002 -> stiffness ratio > 1000)
    stiff_primary = PrimaryConfig(lambda_0=np.full(6, 2.5), kappa_0=np.full(6, 3.0))
    stiff_esc = EscalationConfig(alpha_up=0.05, alpha_down=0.002)
    stiff_ref = run_simulation(
        init, events, 40.0,
        SimulationConfig(
            architecture=ArchitectureType.B1, primary=stiff_primary, escalation=stiff_esc,
            dt=0.01, integration_method=IntegrationMethod.RK45,
        ),
    )

    stiff_table = []
    for dt in (1.0, 0.1, 0.01):
        for method in (IntegrationMethod.EULER, IntegrationMethod.RK4, IntegrationMethod.EXACT):
            res = run_simulation(
                init, events, 40.0,
                SimulationConfig(
                    architecture=ArchitectureType.B1, primary=stiff_primary, escalation=stiff_esc,
                    dt=dt, integration_method=method,
                ),
            )
            ref_idx = [int(np.argmin(np.abs(stiff_ref.t_hist - k))) for k in range(41)]
            cur_idx = [int(np.argmin(np.abs(res.t_hist - k))) for k in range(41)]
            e_diff = np.abs(res.E_hist[cur_idx] - stiff_ref.E_hist[ref_idx])
            stiff_table.append({
                "dt": dt,
                "method": method.value,
                "max_E_err": float(np.max(e_diff)),
                "final_E_err": float(np.max(e_diff[-1])),
                "clip_events": res.diagnostics.clip_events,
                "unstable_or_clipped": res.diagnostics.clip_events > 0 or float(np.max(e_diff)) > 0.05,
            })

    return {
        "standard_regime": standard_table,
        "stiff_multiscale_regime": stiff_table,
        "stiffness_ratio_lambda_over_alpha_down": 2.5 / 0.002,
    }