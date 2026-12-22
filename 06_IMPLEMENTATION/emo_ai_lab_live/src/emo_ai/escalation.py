"""Experimental escalation architectures (B1, B2, B3, C) and ablations."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray

from enum import Enum
from .state import AXIS_PAIRS, ArchitectureType
from .primary_dynamics import PrimaryConfig


class ModulationLaw(str, Enum):
    """Selectable modulation laws for (lambda(P), kappa(P)) preserving ORIGINAL as baseline."""

    ORIGINAL = "original"                      # lambda_0 / (1 + m_lam*P), kappa_0 * (1 + m_kap*P)
    MICHAELIS_MENTEN = "michaelis_menten"      # g(P) = P / (K + P) inside original ratio/product form
    EXP_SATURATING = "exp_saturating"          # g(P) = 1 - exp(-P / K) inside original ratio/product form
    BOUNDED_HILL = "bounded_hill"              # bounded Hill response with P^n/(K^n+P^n)


@dataclass(frozen=True)
class EscalationConfig:
    """Configurable parameters for candidate escalation architectures B1, B2, B3, and C."""

    alpha_up: float = 0.08
    alpha_down: float = 0.005
    alpha_down_mode1: float = 0.003
    theta_rel: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 0.30, dtype=np.float64))
    weights: NDArray[np.float64] = field(default_factory=lambda: np.ones(6, dtype=np.float64))
    power_p: float = 1.5
    shock_eta: float = 0.20
    coincidence_gamma: float = 0.25

    # Modulation of primary coordinates:
    # ORIGINAL: lambda_i = lambda_0 / (1 + m_lam * P), kappa_i = kappa_0 * (1 + m_kap * P)
    mod_lambda: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 2.0, dtype=np.float64))
    mod_kappa: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 1.5, dtype=np.float64))
    modulation_law: ModulationLaw = ModulationLaw.BOUNDED_HILL
    k_sat_lambda: float = 0.35
    k_sat_kappa: float = 0.25
    hill_n: float = 1.0
    delta_lambda_max: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 0.50, dtype=np.float64))
    delta_kappa_max: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 0.60, dtype=np.float64))

    # Ablation switches
    use_threshold: bool = True
    use_shock: bool = True
    use_coincidence: bool = True
    use_r_feedback: bool = True

    # Architecture C hybrid discrete-mode parameters
    theta_on: float = 0.50
    theta_off: float = 0.20
    theta_crit: float = 0.85
    dwell_enter: float = 5.0
    dwell_exit: float = 10.0
    mode1_lambda_scale: float = 0.55
    mode1_kappa_scale: float = 1.40
    mode1_attractor_shift: NDArray[np.float64] = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    mode1_coupling: NDArray[np.float64] = field(default_factory=lambda: np.zeros((6, 6), dtype=np.float64))

    def __post_init__(self) -> None:
        for fname in ("theta_rel", "weights", "mod_lambda", "mod_kappa", "delta_lambda_max", "delta_kappa_max", "mode1_attractor_shift"):
            arr = np.asarray(getattr(self, fname), dtype=np.float64).copy()
            if arr.shape != (6,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"{fname} must be finite shape (6,)")
            object.__setattr__(self, fname, arr)
        cmat = np.asarray(self.mode1_coupling, dtype=np.float64).copy()
        if cmat.shape != (6, 6) or not np.all(np.isfinite(cmat)):
            raise ValueError("mode1_coupling must be finite shape (6, 6)")
        np.fill_diagonal(cmat, 0.0)
        object.__setattr__(self, "mode1_coupling", cmat)

        if self.alpha_up < 0.0 or self.alpha_down <= 0.0 or self.alpha_down_mode1 <= 0.0:
            raise ValueError("alpha_up >= 0 and alpha_down, alpha_down_mode1 > 0 required")
        if self.power_p < 1.0:
            raise ValueError("power_p must be >= 1.0")
        if self.k_sat_lambda <= 0.0 or self.k_sat_kappa <= 0.0:
            raise ValueError("k_sat_lambda and k_sat_kappa must be > 0")
        if self.hill_n < 1.0 or not np.isfinite(self.hill_n):
            raise ValueError("hill_n must be finite and >= 1.0")
        if np.any(self.delta_lambda_max < 0.0) or np.any(self.delta_lambda_max >= 1.0):
            raise ValueError("delta_lambda_max must lie in [0.0, 1.0) to preserve positive decay")
        if np.any(self.delta_kappa_max < 0.0):
            raise ValueError("delta_kappa_max must be >= 0")
        if not (0.0 < self.theta_off < self.theta_on <= self.theta_crit <= 1.0):
            raise ValueError("Thresholds must satisfy 0 < theta_off < theta_on <= theta_crit <= 1")
        if self.dwell_enter < 0.0 or self.dwell_exit < 0.0:
            raise ValueError("dwell_enter and dwell_exit must be >= 0")


def escalation_dim(arch: ArchitectureType) -> int:
    if arch in (ArchitectureType.A, ArchitectureType.B1, ArchitectureType.C):
        return 1
    if arch == ArchitectureType.B2:
        return 3
    if arch == ArchitectureType.B3:
        return 6
    raise ValueError(f"Unknown architecture {arch}")


def _subset_drive(
    indices: tuple[int, ...],
    R_pos: NDArray[np.float64],
    u: NDArray[np.float64],
    cfg: EscalationConfig,
) -> float:
    drive = 0.0
    for idx in indices:
        if cfg.use_r_feedback:
            thresh = cfg.theta_rel[idx] if cfg.use_threshold else 0.0
            exc = max(0.0, float(R_pos[idx]) - thresh)
            if exc > 0.0:
                drive += float(cfg.weights[idx]) * (exc ** cfg.power_p)
        if cfg.use_shock:
            drive += cfg.shock_eta * float(u[idx])
    if cfg.use_r_feedback and cfg.use_coincidence and len(indices) >= 2:
        for a_pos in range(len(indices)):
            for b_pos in range(a_pos + 1, len(indices)):
                i, j = indices[a_pos], indices[b_pos]
                drive += cfg.coincidence_gamma * float(R_pos[i]) * float(R_pos[j])
    return drive


def compute_escalation_derivative(
    P: NDArray[np.float64],
    R_pos: NDArray[np.float64],
    u: NDArray[np.float64],
    arch: ArchitectureType,
    mode: int,
    permitted_for_escalation: bool,
    cfg: EscalationConfig,
) -> NDArray[np.float64]:
    """Compute dP/dt; without active permitted event input, only alpha_down decay remains.

    Under standard provenance policies, permitted_for_escalation is true only while
    a corroborated event is active. UNFILTERED_CONTROL is a deliberate negative control.
    """
    if arch == ArchitectureType.A:
        return np.zeros_like(P)

    alpha_down = cfg.alpha_down_mode1 if (arch == ArchitectureType.C and mode == 1) else cfg.alpha_down

    if arch in (ArchitectureType.B1, ArchitectureType.C):
        drive = _subset_drive((0, 1, 2, 3, 4, 5), R_pos, u, cfg) if permitted_for_escalation else 0.0
        return np.array([cfg.alpha_up * drive * (1.0 - P[0]) - alpha_down * P[0]], dtype=np.float64)

    if arch == ArchitectureType.B2:
        dP = np.zeros(3, dtype=np.float64)
        for ax_idx, pair in enumerate(AXIS_PAIRS):
            drive = _subset_drive(pair, R_pos, u, cfg) if permitted_for_escalation else 0.0
            dP[ax_idx] = cfg.alpha_up * drive * (1.0 - P[ax_idx]) - alpha_down * P[ax_idx]
        return dP

    if arch == ArchitectureType.B3:
        dP = np.zeros(6, dtype=np.float64)
        for i in range(6):
            drive = _subset_drive((i,), R_pos, u, cfg) if permitted_for_escalation else 0.0
            dP[i] = cfg.alpha_up * drive * (1.0 - P[i]) - alpha_down * P[i]
        return dP

    raise ValueError(f"Unsupported architecture {arch}")


def expand_escalation_to_6(P: NDArray[np.float64], arch: ArchitectureType) -> NDArray[np.float64]:
    if arch == ArchitectureType.A:
        return np.zeros(6, dtype=np.float64)
    if arch in (ArchitectureType.B1, ArchitectureType.C):
        return np.full(6, float(P[0]), dtype=np.float64)
    if arch == ArchitectureType.B2:
        return np.array([P[0], P[0], P[1], P[1], P[2], P[2]], dtype=np.float64)
    if arch == ArchitectureType.B3:
        return P.copy()
    raise ValueError(f"Unsupported architecture {arch}")


def compute_modulated_primary_params(
    primary_cfg: PrimaryConfig,
    B: NDArray[np.float64],
    P: NDArray[np.float64],
    arch: ArchitectureType,
    mode: int,
    esc_cfg: EscalationConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64]]:
    """Return effective (lambda, kappa, B_eff_override, beta_coupling) under architecture & mode."""
    if arch == ArchitectureType.A:
        return primary_cfg.lambda_0, primary_cfg.kappa_0, None, primary_cfg.beta_coupling

    p6 = expand_escalation_to_6(P, arch)
    if esc_cfg.modulation_law == ModulationLaw.ORIGINAL:
        lam = primary_cfg.lambda_0 / (1.0 + esc_cfg.mod_lambda * p6)
        kap = primary_cfg.kappa_0 * (1.0 + esc_cfg.mod_kappa * p6)
    elif esc_cfg.modulation_law == ModulationLaw.MICHAELIS_MENTEN:
        g_lam = p6 / (esc_cfg.k_sat_lambda + p6)
        g_kap = p6 / (esc_cfg.k_sat_kappa + p6)
        lam = primary_cfg.lambda_0 / (1.0 + esc_cfg.mod_lambda * g_lam)
        kap = primary_cfg.kappa_0 * (1.0 + esc_cfg.mod_kappa * g_kap)
    elif esc_cfg.modulation_law == ModulationLaw.EXP_SATURATING:
        g_lam = 1.0 - np.exp(-p6 / esc_cfg.k_sat_lambda)
        g_kap = 1.0 - np.exp(-p6 / esc_cfg.k_sat_kappa)
        lam = primary_cfg.lambda_0 / (1.0 + esc_cfg.mod_lambda * g_lam)
        kap = primary_cfg.kappa_0 * (1.0 + esc_cfg.mod_kappa * g_kap)
    elif esc_cfg.modulation_law == ModulationLaw.BOUNDED_HILL:
        n = esc_cfg.hill_n
        p_n = p6 if n == 1.0 else np.power(np.maximum(p6, 0.0), n)
        g_lam = p_n / ((esc_cfg.k_sat_lambda ** n) + p_n)
        g_kap = p_n / ((esc_cfg.k_sat_kappa ** n) + p_n)
        lam = primary_cfg.lambda_0 * (1.0 - esc_cfg.delta_lambda_max * g_lam)
        kap = primary_cfg.kappa_0 * (1.0 + esc_cfg.delta_kappa_max * g_kap)
    else:
        raise ValueError(f"Unsupported modulation law {esc_cfg.modulation_law}")

    b_override = None
    beta_eff = primary_cfg.beta_coupling

    if arch == ArchitectureType.C and mode == 1:
        lam = lam * esc_cfg.mode1_lambda_scale
        kap = kap * esc_cfg.mode1_kappa_scale
        if np.any(esc_cfg.mode1_attractor_shift != 0.0):
            b_override = np.clip(B + esc_cfg.mode1_attractor_shift, 0.0, 1.0)
        if np.any(esc_cfg.mode1_coupling != 0.0):
            beta_eff = primary_cfg.beta_coupling + esc_cfg.mode1_coupling

    return lam, kap, b_override, beta_eff


def update_hybrid_mode(
    mode: int,
    dwell_on_time: float,
    dwell_off_time: float,
    P_scalar: float,
    dt: float,
    permitted_for_escalation: bool,
    cfg: EscalationConfig,
) -> tuple[int, float, float]:
    """Update discrete mode m in {0, 1} with hysteresis + dwell timers."""
    if mode == 0:
        if permitted_for_escalation and P_scalar >= cfg.theta_crit:
            return 1, 0.0, 0.0
        if permitted_for_escalation and P_scalar >= cfg.theta_on:
            new_dwell_on = dwell_on_time + dt
            if new_dwell_on >= cfg.dwell_enter:
                return 1, 0.0, 0.0
            return 0, new_dwell_on, 0.0
        return 0, 0.0, 0.0

    # mode == 1
    if P_scalar <= cfg.theta_off:
        new_dwell_off = dwell_off_time + dt
        if new_dwell_off >= cfg.dwell_exit:
            return 0, 0.0, 0.0
        return 1, 0.0, new_dwell_off
    return 1, 0.0, 0.0