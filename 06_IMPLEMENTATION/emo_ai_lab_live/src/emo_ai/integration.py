"""Controlled numerical integration methods (Euler, RK4, RK45, Exact/Split) with failure logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from .state import ArchitectureType
from .coordinates import BoundaryPolicy, compute_relative_excursion
from .baselines import BaselineConfig, BaselinePolicy, compute_baseline_derivative
from .primary_dynamics import PrimaryConfig, exact_primary_step, primary_derivative
from .escalation import (
    EscalationConfig,
    compute_escalation_derivative,
    compute_modulated_primary_params,
)


class IntegrationMethod(str, Enum):
    EXACT = "exact"   # Analytical exponential for A (beta==0); Strang/operator-split for B1/B2/B3/C
    EULER = "euler"
    RK4 = "rk4"
    RK45 = "rk45"


@dataclass
class IntegrationDiagnostics:
    clip_events: int = 0
    non_finite_events: int = 0
    solver_failures: int = 0
    notes: list[str] = field(default_factory=list)
    dropped_events: int = 0


def _rhs(
    E: NDArray[np.float64],
    B: NDArray[np.float64],
    P: NDArray[np.float64],
    u: NDArray[np.float64],
    u_escalation: NDArray[np.float64],
    arch: ArchitectureType,
    mode: int,
    permitted_esc: bool,
    permitted_base: bool | NDArray[np.bool_],
    base_dwell: float | NDArray[np.float64],
    primary_cfg: PrimaryConfig,
    base_cfg: BaselineConfig,
    esc_cfg: EscalationConfig,
    boundary_policy: BoundaryPolicy,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    E_safe = np.clip(E, 0.0, 1.0)
    B_safe = np.clip(B, 0.0, 1.0)
    P_safe = np.clip(P, 0.0, 1.0)

    exc = compute_relative_excursion(
        E_safe, B_safe, policy=boundary_policy,
        clamp_min=base_cfg.clamp_min, clamp_max=base_cfg.clamp_max,
    )
    lam, kap, b_override, beta_eff = compute_modulated_primary_params(
        primary_cfg, B_safe, P_safe, arch, mode, esc_cfg
    )
    dE = primary_derivative(E_safe, B_safe, u, lam, kap, beta_coupling=beta_eff, B_eff_override=b_override)
    dB = compute_baseline_derivative(E_safe, B_safe, permitted_base, base_dwell, base_cfg)
    dP = compute_escalation_derivative(
        P_safe, exc.R_pos, u_escalation, arch, mode, permitted_esc, esc_cfg
    )
    return dE, dB, dP


def integrate_step(
    E: NDArray[np.float64],
    B: NDArray[np.float64],
    P: NDArray[np.float64],
    dt: float,
    u: NDArray[np.float64],
    arch: ArchitectureType,
    mode: int,
    permitted_esc: bool,
    permitted_base: bool | NDArray[np.bool_],
    base_dwell: float | NDArray[np.float64],
    primary_cfg: PrimaryConfig,
    base_cfg: BaselineConfig,
    esc_cfg: EscalationConfig,
    boundary_policy: BoundaryPolicy,
    method: IntegrationMethod,
    diag: IntegrationDiagnostics,
    u_escalation: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Advance (E, B, P) by dt under constant (u, mode, permissions) over this step."""
    if not np.isfinite(dt) or dt < 0.0:
        raise ValueError(f"dt must be finite and >= 0.0, got {dt}")
    if dt == 0.0:
        return E.copy(), B.copy(), P.copy()

    if np.iscomplexobj(u):
        raise ValueError(f"u must be real-valued with shape (6,), got dtype {np.asarray(u).dtype}")
    try:
        u_arr = np.asarray(u, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"u must be a real numeric vector of shape (6,), got {type(u).__name__}") from exc
    if u_arr.shape != (6,):
        raise ValueError(f"u must have shape (6,), got {u_arr.shape}")
    if not np.all(np.isfinite(u_arr)):
        diag.non_finite_events += 1
        raise FloatingPointError(f"Non-finite input vector u encountered under {method.value}: {u_arr}")

    if u_escalation is None:
        u_esc_arr = u_arr
    else:
        if np.iscomplexobj(u_escalation):
            raise ValueError(
                f"u_escalation must be real-valued with shape (6,), got dtype {np.asarray(u_escalation).dtype}"
            )
        try:
            u_esc_arr = np.asarray(u_escalation, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("u_escalation must be a real numeric vector of shape (6,)") from exc
        if u_esc_arr.shape != (6,):
            raise ValueError(f"u_escalation must have shape (6,), got {u_esc_arr.shape}")
        if not np.all(np.isfinite(u_esc_arr)):
            diag.non_finite_events += 1
            raise FloatingPointError(
                f"Non-finite input vector u_escalation encountered under {method.value}: {u_esc_arr}"
            )

    p_dim = P.shape[0]

    if method == IntegrationMethod.EXACT:
        # Exact analytical E step when beta == 0; frozen-coefficient exponential P/B step
        dE0, dB0, dP0 = _rhs(
            E, B, P, u_arr, u_esc_arr, arch, mode, permitted_esc, permitted_base, base_dwell,
            primary_cfg, base_cfg, esc_cfg, boundary_policy,
        )
        # Half-step P, B for midpoint modulation
        P_mid = np.clip(P + 0.5 * dt * dP0, 0.0, 1.0)
        B_mid = np.clip(B + 0.5 * dt * dB0, 0.0, 1.0)
        lam, kap, b_override, beta_eff = compute_modulated_primary_params(
            primary_cfg, B_mid, P_mid, arch, mode, esc_cfg
        )
        if np.any(beta_eff != 0.0):
            # Coupled primary matrix -> fall back cleanly to RK4 and log note once
            fallback_note = "EXACT fell back to RK4 (non-zero beta_eff)"
            if fallback_note not in diag.notes:
                diag.notes.append(fallback_note)
            return integrate_step(
                E, B, P, dt, u_arr, arch, mode, permitted_esc, permitted_base, base_dwell,
                primary_cfg, base_cfg, esc_cfg, boundary_policy, IntegrationMethod.RK4, diag,
            )
        E_next = exact_primary_step(E, B_mid, u_arr, dt, lam, kap, B_eff_override=b_override)
        # Piecewise-constant exponential updates for B and P, holding E_mid,
        # R_pos, and u_arr fixed over this step. These are exact for the frozen
        # coefficients, not for the fully coupled continuous system.
        E_mid = 0.5 * (E + E_next)
        exc_mid = compute_relative_excursion(
            E_mid, B_mid, policy=boundary_policy,
            clamp_min=base_cfg.clamp_min, clamp_max=base_cfg.clamp_max,
        )

        # dP/dt = alpha_up * F * (1 - P) - alpha_down * P.
        # Evaluating the existing drive law at P=0 gives alpha_up * F.
        if esc_cfg.alpha_up > 0.0:
            drive_at_zero = compute_escalation_derivative(
                np.zeros_like(P), exc_mid.R_pos, u_esc_arr, arch, mode, permitted_esc, esc_cfg
            )
            forcing = np.maximum(drive_at_zero, 0.0) / esc_cfg.alpha_up
        else:
            forcing = np.zeros_like(P)
        alpha_down = (
            esc_cfg.alpha_down_mode1
            if (arch == ArchitectureType.C and mode == 1)
            else esc_cfg.alpha_down
        )
        k_p = esc_cfg.alpha_up * forcing + alpha_down
        p_star = (esc_cfg.alpha_up * forcing) / k_p
        P_next = p_star + (P - p_star) * np.exp(-k_p * dt)

        # Baseline gate is coordinate-local for this step. BOUNDED_ANCHOR adds
        # its independent restoring term even while the migration gate is shut.
        # Gate against the step-start baseline so a large provisional half-step
        # cannot move B_mid to E_mid and then incorrectly close its own gate.
        displacement = np.abs(E_mid - B)
        if base_cfg.policy == BaselinePolicy.FROZEN:
            gate = np.zeros(6, dtype=np.float64)
        else:
            permitted_vec = np.asarray(permitted_base, dtype=bool)
            if permitted_vec.ndim == 0:
                permitted_vec = np.full(6, bool(permitted_vec), dtype=bool)
            dwell_vec = np.asarray(base_dwell, dtype=np.float64)
            if dwell_vec.ndim == 0:
                dwell_vec = np.full(6, float(dwell_vec), dtype=np.float64)
            if permitted_vec.shape != (6,) or dwell_vec.shape != (6,):
                raise ValueError("baseline permission and dwell must be scalar or shape (6,)")
            gate = (permitted_vec & (dwell_vec >= base_cfg.min_dwell_time) &
                    (displacement >= base_cfg.min_displacement)).astype(np.float64)
        anchor_rate = (
            1.0 / base_cfg.tau_anchor
            if base_cfg.policy == BaselinePolicy.BOUNDED_ANCHOR
            else np.zeros(6, dtype=np.float64)
        )
        migration_rate = gate / base_cfg.tau_B
        k_b = migration_rate + anchor_rate
        B_next = B.copy()
        active = k_b > 0.0
        if np.any(active):
            b_star = np.zeros(6, dtype=np.float64)
            b_star[active] = (
                migration_rate[active] * E_mid[active]
                + anchor_rate[active] * base_cfg.B_anchor[active]
            ) / k_b[active]
            B_next[active] = b_star[active] + (B[active] - b_star[active]) * np.exp(-k_b[active] * dt)

    elif method == IntegrationMethod.EULER:
        dE, dB, dP = _rhs(
            E, B, P, u_arr, u_esc_arr, arch, mode, permitted_esc, permitted_base, base_dwell,
            primary_cfg, base_cfg, esc_cfg, boundary_policy,
        )
        E_next = E + dt * dE
        B_next = B + dt * dB
        P_next = P + dt * dP

    elif method == IntegrationMethod.RK4:
        k1E, k1B, k1P = _rhs(
            E, B, P, u_arr, u_esc_arr, arch, mode, permitted_esc, permitted_base, base_dwell,
            primary_cfg, base_cfg, esc_cfg, boundary_policy,
        )
        k2E, k2B, k2P = _rhs(
            E + 0.5 * dt * k1E, B + 0.5 * dt * k1B, P + 0.5 * dt * k1P,
            u_arr, u_esc_arr, arch, mode, permitted_esc, permitted_base, base_dwell,
            primary_cfg, base_cfg, esc_cfg, boundary_policy,
        )
        k3E, k3B, k3P = _rhs(
            E + 0.5 * dt * k2E, B + 0.5 * dt * k2B, P + 0.5 * dt * k2P,
            u_arr, u_esc_arr, arch, mode, permitted_esc, permitted_base, base_dwell,
            primary_cfg, base_cfg, esc_cfg, boundary_policy,
        )
        k4E, k4B, k4P = _rhs(
            E + dt * k3E, B + dt * k3B, P + dt * k3P,
            u_arr, u_esc_arr, arch, mode, permitted_esc, permitted_base, base_dwell,
            primary_cfg, base_cfg, esc_cfg, boundary_policy,
        )
        E_next = E + (dt / 6.0) * (k1E + 2.0 * k2E + 2.0 * k3E + k4E)
        B_next = B + (dt / 6.0) * (k1B + 2.0 * k2B + 2.0 * k3B + k4B)
        P_next = P + (dt / 6.0) * (k1P + 2.0 * k2P + 2.0 * k3P + k4P)

    elif method == IntegrationMethod.RK45:
        y0 = np.concatenate([E, B, P])

        def ivp_fun(_t_local: float, y: NDArray[np.float64]) -> NDArray[np.float64]:
            dE, dB, dP = _rhs(
                y[:6], y[6:12], y[12:12 + p_dim], u_arr, u_esc_arr, arch, mode,
                permitted_esc, permitted_base, base_dwell,
                primary_cfg, base_cfg, esc_cfg, boundary_policy,
            )
            return np.concatenate([dE, dB, dP])

        sol = solve_ivp(ivp_fun, (0.0, dt), y0, method="RK45", rtol=1e-8, atol=1e-10)
        if not sol.success:
            diag.solver_failures += 1
            diag.notes.append(f"RK45 failed at dt={dt}: {sol.message}")
            raise RuntimeError(f"RK45 integration failed: {sol.message}")
        y1 = sol.y[:, -1]
        E_next, B_next, P_next = y1[:6], y1[6:12], y1[12:12 + p_dim]
    else:
        raise ValueError(f"Unknown integration method {method}")

    for arr in (E_next, B_next, P_next):
        if not np.all(np.isfinite(arr)):
            diag.non_finite_events += 1
            raise FloatingPointError(f"Non-finite state encountered under {method.value}: {arr}")

    # Enforce the configured baseline interval for every adaptive policy.
    # FROZEN is deliberately exempt: it preserves a diagnostic boundary state.
    adaptive_baseline = base_cfg.policy != BaselinePolicy.FROZEN
    baseline_clipped = bool(
        adaptive_baseline
        and (np.any(B_next < base_cfg.clamp_min - 1e-12)
             or np.any(B_next > base_cfg.clamp_max + 1e-12))
    )
    domain_clipped = (
        np.any(E_next < -1e-12)
        or np.any(E_next > 1.0 + 1e-12)
        or (not adaptive_baseline and (np.any(B_next < -1e-12) or np.any(B_next > 1.0 + 1e-12)))
        or np.any(P_next < -1e-12)
        or np.any(P_next > 1.0 + 1e-12)
    )
    if baseline_clipped or domain_clipped:
        diag.clip_events += 1
        note = (
            f"Boundary clipping under {method.value} (dt={dt}): "
            f"max_E={np.max(E_next):.6f}, min_E={np.min(E_next):.6f}, "
            f"max_B={np.max(B_next):.6f}, min_B={np.min(B_next):.6f}, "
            f"max_P={np.max(P_next):.6f}, min_P={np.min(P_next):.6f}"
        )
        if baseline_clipped:
            note += f"; adaptive baseline clamp=[{base_cfg.clamp_min:.6f}, {base_cfg.clamp_max:.6f}]"
        diag.notes.append(note)

    B_clamped = (
        np.clip(B_next, base_cfg.clamp_min, base_cfg.clamp_max)
        if adaptive_baseline
        else np.clip(B_next, 0.0, 1.0)
    )
    return np.clip(E_next, 0.0, 1.0), B_clamped, np.clip(P_next, 0.0, 1.0)