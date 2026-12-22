"""Cross-architecture comparison (A, B1, B2, B3, C) on held-out trajectories with no leakage."""

from __future__ import annotations

import time
import numpy as np
from scipy.optimize import least_squares

from emo_ai.state import ArchitectureType, EmoState, convert_state_for_arch
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.escalation import EscalationConfig
from emo_ai.integration import IntegrationMethod
from emo_ai.metrics import gaussian_aic_bic, mae, rmse
from emo_ai.simulation import SimulationConfig, run_simulation


def _make_episode(seed: int) -> tuple[list[ObservationEvent], float]:
    rng = np.random.default_rng(seed)
    events = []
    # Mix of X and Z axis stimuli with varying lengths/intensities
    for k in range(3):
        t0 = float(k * 45 + rng.uniform(0.0, 5.0))
        dur = float(rng.uniform(5.0, 18.0))
        amp_x = float(rng.uniform(0.35, 0.95))
        amp_z = float(rng.uniform(0.0, 0.65)) if rng.random() > 0.4 else 0.0
        events.append(
            ObservationEvent(
                t_start=t0, t_end=t0 + dur,
                source_type=SourceType.EXTERNAL_OBSERVED,
                evidence_type=EvidenceType.SENSOR,
                raw_appraisal=(amp_x, 0.0, 0.0, 0.0, amp_z, 0.0),
                corroborated=True,
            )
        )
    return events, 150.0


def _build_cfg(arch: ArchitectureType, vec: np.ndarray) -> SimulationConfig:
    if arch == ArchitectureType.A:
        lam, kap = float(vec[0]), float(vec[1])
        return SimulationConfig(
            architecture=arch,
            primary=PrimaryConfig(lambda_0=np.full(6, lam), kappa_0=np.full(6, kap)),
            dt=2.0,
            integration_method=IntegrationMethod.RK4,
        )
    if arch in (ArchitectureType.B1, ArchitectureType.B2, ArchitectureType.B3):
        lam, kap, a_up, a_dn, m_lam, m_kap = [float(x) for x in vec[:6]]
        return SimulationConfig(
            architecture=arch,
            primary=PrimaryConfig(lambda_0=np.full(6, lam), kappa_0=np.full(6, kap)),
            escalation=EscalationConfig(
                alpha_up=a_up, alpha_down=a_dn,
                mod_lambda=np.full(6, m_lam), mod_kappa=np.full(6, m_kap),
            ),
            dt=2.0,
            integration_method=IntegrationMethod.RK4,
        )
    # Architecture C
    lam, kap, a_up, a_dn, m_lam, m_kap, th_on, m1_lam = [float(x) for x in vec[:8]]
    th_off = min(0.25, th_on * 0.5)
    return SimulationConfig(
        architecture=ArchitectureType.C,
        primary=PrimaryConfig(lambda_0=np.full(6, lam), kappa_0=np.full(6, kap)),
        escalation=EscalationConfig(
            alpha_up=a_up, alpha_down=a_dn, alpha_down_mode1=0.6 * a_dn,
            mod_lambda=np.full(6, m_lam), mod_kappa=np.full(6, m_kap),
            theta_on=th_on, theta_off=th_off, theta_crit=0.90,
            dwell_enter=2.0, dwell_exit=6.0, mode1_lambda_scale=m1_lam, mode1_kappa_scale=1.35,
        ),
        dt=2.0,
        integration_method=IntegrationMethod.RK4,
    )


def _param_spec(arch: ArchitectureType) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if arch == ArchitectureType.A:
        # (lambda_0, kappa_0)
        return np.array([0.05, 0.25]), np.array([0.01, 0.05]), np.array([0.20, 0.80]), 2
    if arch in (ArchitectureType.B1, ArchitectureType.B2, ArchitectureType.B3):
        # (lambda_0, kappa_0, alpha_up, alpha_down, mod_lambda, mod_kappa) + state dim cost note
        return (
            np.array([0.05, 0.25, 0.06, 0.005, 1.5, 1.2]),
            np.array([0.01, 0.05, 0.005, 0.001, 0.0, 0.0]),
            np.array([0.20, 0.80, 0.25, 0.05, 5.0, 4.0]),
            6,
        )
    # Architecture C
    return (
        np.array([0.05, 0.25, 0.06, 0.005, 1.5, 1.2, 0.45, 0.60]),
        np.array([0.01, 0.05, 0.005, 0.001, 0.0, 0.0, 0.30, 0.25]),
        np.array([0.20, 0.80, 0.25, 0.05, 5.0, 4.0, 0.75, 1.00]),
        8,
    )


def run_architecture_comparison() -> dict:
    """Fit A, B1, B2, B3, C on training episodes and evaluate strictly on held-out episodes."""
    init = EmoState.create(E=[0.20] * 6, B=[0.20] * 6)
    rng = np.random.default_rng(123)

    train_eps = [_make_episode(seed=10 + k) for k in range(3)]
    test_eps = [_make_episode(seed=100 + k) for k in range(3)]

    truth_configs = {
        "truth_A_fixed": SimulationConfig(
            architecture=ArchitectureType.A,
            primary=PrimaryConfig(lambda_0=np.full(6, 0.06), kappa_0=np.full(6, 0.30)),
            dt=2.0, integration_method=IntegrationMethod.RK4,
        ),
        "truth_B1_global": SimulationConfig(
            architecture=ArchitectureType.B1,
            primary=PrimaryConfig(lambda_0=np.full(6, 0.06), kappa_0=np.full(6, 0.30)),
            escalation=EscalationConfig(alpha_up=0.08, alpha_down=0.004, mod_lambda=np.full(6, 2.5), mod_kappa=np.full(6, 1.8)),
            dt=2.0, integration_method=IntegrationMethod.RK4,
        ),
        "truth_B2_axis": SimulationConfig(
            architecture=ArchitectureType.B2,
            primary=PrimaryConfig(lambda_0=np.full(6, 0.06), kappa_0=np.full(6, 0.30)),
            escalation=EscalationConfig(alpha_up=0.09, alpha_down=0.004, mod_lambda=np.full(6, 2.8), mod_kappa=np.full(6, 2.0)),
            dt=2.0, integration_method=IntegrationMethod.RK4,
        ),
        "truth_C_hybrid": SimulationConfig(
            architecture=ArchitectureType.C,
            primary=PrimaryConfig(lambda_0=np.full(6, 0.06), kappa_0=np.full(6, 0.30)),
            escalation=EscalationConfig(
                alpha_up=0.09, alpha_down=0.004, alpha_down_mode1=0.002,
                mod_lambda=np.full(6, 2.0), mod_kappa=np.full(6, 1.5),
                theta_on=0.45, theta_off=0.18, theta_crit=0.85,
                dwell_enter=2.0, dwell_exit=6.0, mode1_lambda_scale=0.45, mode1_kappa_scale=1.50,
            ),
            dt=2.0, integration_method=IntegrationMethod.RK4,
        ),
    }

    report = {}
    for truth_name, truth_cfg in truth_configs.items():
        init_truth = convert_state_for_arch(init, truth_cfg.architecture, p_policy="broadcast")
        # Generate noisy training observations (sigma=0.015) and clean held-out trajectories
        train_obs = []
        for evs, dur in train_eps:
            res = run_simulation(init_truth, evs, dur, truth_cfg)
            noisy = np.clip(res.E_hist + rng.normal(0.0, 0.015, size=res.E_hist.shape), 0.0, 1.0)
            train_obs.append((evs, dur, noisy))

        test_clean = []
        for evs, dur in test_eps:
            res = run_simulation(init_truth, evs, dur, truth_cfg)
            test_clean.append((evs, dur, res.E_hist))

        arch_rows = {}
        for cand_arch in (ArchitectureType.A, ArchitectureType.B1, ArchitectureType.B2, ArchitectureType.B3, ArchitectureType.C):
            init_candidate = convert_state_for_arch(init, cand_arch, p_policy="broadcast")
            x0, lb, ub, n_params = _param_spec(cand_arch)

            def residuals(x: np.ndarray) -> np.ndarray:
                cfg = _build_cfg(cand_arch, x)
                errs = []
                for evs, dur, obs in train_obs:
                    pred = run_simulation(init_candidate, evs, dur, cfg).E_hist
                    errs.append((pred - obs).ravel())
                return np.concatenate(errs)

            t0_fit = time.perf_counter()
            opt = least_squares(residuals, x0, bounds=(lb, ub), max_nfev=35, xtol=1e-4, ftol=1e-4)
            fit_sec = time.perf_counter() - t0_fit
            best_cfg = _build_cfg(cand_arch, opt.x)

            # Evaluate strictly on held-out test episodes (full multi-step rollout & 1-step slice)
            t0_eval = time.perf_counter()
            preds = []
            targets = []
            one_step_errs = []
            for evs, dur, tgt in test_clean:
                pred = run_simulation(init, evs, dur, best_cfg).E_hist
                preds.append(pred)
                targets.append(tgt)
                one_step_errs.append(np.abs(np.diff(pred, axis=0) - np.diff(tgt, axis=0)))
            eval_sec = time.perf_counter() - t0_eval

            pred_all = np.vstack(preds)
            tgt_all = np.vstack(targets)
            held_rmse = rmse(pred_all, tgt_all)
            held_mae = mae(pred_all, tgt_all)
            one_step_rmse = float(np.sqrt(np.mean(np.vstack(one_step_errs) ** 2)))
            aic, bic = gaussian_aic_bic(pred_all, tgt_all, n_params=n_params)

            arch_rows[cand_arch.value] = {
                "n_fitted_params": n_params,
                "state_dim_total": 12 + (0 if cand_arch == ArchitectureType.A else (1 if cand_arch in (ArchitectureType.B1, ArchitectureType.C) else (3 if cand_arch == ArchitectureType.B2 else 6))),
                "held_out_rollout_rmse": held_rmse,
                "held_out_rollout_mae": held_mae,
                "held_out_one_step_delta_rmse": one_step_rmse,
                "held_out_gaussian_aic": aic,
                "held_out_gaussian_bic": bic,
                "fit_time_sec": fit_sec,
                "eval_time_sec": eval_sec,
            }
        report[truth_name] = arch_rows
    return report