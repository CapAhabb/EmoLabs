"""Adaptive baseline dynamics (UNRESOLVED-02 isolated behind BaselinePolicy)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from numpy.typing import NDArray


class BaselinePolicy(str, Enum):
    """Isolates UNRESOLVED-02 baseline update law (missing closed-form equation in PDF/Notes)."""

    FROZEN = "frozen"
    GATED_SLOW_EMA = "gated_slow_ema"
    BOUNDED_ANCHOR = "bounded_anchor"


@dataclass(frozen=True)
class BaselineConfig:
    policy: BaselinePolicy = BaselinePolicy.GATED_SLOW_EMA
    tau_B: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 600.0, dtype=np.float64))
    tau_anchor: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 3600.0, dtype=np.float64))
    B_anchor: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 0.25, dtype=np.float64))
    min_dwell_time: float = 30.0
    min_displacement: float = 0.10
    clamp_min: float = 0.05
    clamp_max: float = 0.95

    def __post_init__(self) -> None:
        for name in ("tau_B", "tau_anchor", "B_anchor"):
            arr = np.asarray(getattr(self, name), dtype=np.float64).copy()
            if arr.shape != (6,):
                raise ValueError(f"{name} must have shape (6,), got {arr.shape}")
            object.__setattr__(self, name, arr)
        if np.any(self.tau_B <= 0.0):
            raise ValueError("tau_B must be > 0")
        if np.any(self.tau_anchor <= 0.0):
            raise ValueError("tau_anchor must be > 0")
        if self.min_dwell_time < 0.0 or self.min_displacement < 0.0:
            raise ValueError("dwell_time and min_displacement must be >= 0")
        if not (0.0 < self.clamp_min < self.clamp_max < 1.0):
            raise ValueError("clamp_min and clamp_max must satisfy 0 < clamp_min < clamp_max < 1")


def compute_baseline_derivative(
    E: NDArray[np.float64],
    B: NDArray[np.float64],
    permitted_for_baseline: bool | NDArray[np.bool_],
    baseline_dwell_time: float | NDArray[np.float64],
    cfg: BaselineConfig,
) -> NDArray[np.float64]:
    """Compute dB/dt strictly independent of escalation state P(t)."""
    if cfg.policy == BaselinePolicy.FROZEN:
        return np.zeros(6, dtype=np.float64)

    disp = np.abs(E - B)
    dwell = np.asarray(baseline_dwell_time, dtype=np.float64)
    if dwell.ndim == 0:
        dwell = np.full(6, float(dwell), dtype=np.float64)
    if dwell.shape != (6,) or not np.all(np.isfinite(dwell)) or np.any(dwell < 0.0):
        raise ValueError("baseline_dwell_time must be finite, non-negative, and scalar or shape (6,)")
    permitted = np.asarray(permitted_for_baseline, dtype=bool)
    if permitted.ndim == 0:
        permitted = np.full(6, bool(permitted), dtype=bool)
    if permitted.shape != (6,):
        raise ValueError("permitted_for_baseline must be scalar or shape (6,)")
    coord_gate = permitted & (dwell >= cfg.min_dwell_time) & (disp >= cfg.min_displacement)

    dB = np.zeros(6, dtype=np.float64)
    dB += coord_gate.astype(np.float64) * (E - B) / cfg.tau_B

    if cfg.policy == BaselinePolicy.BOUNDED_ANCHOR:
        dB -= (B - cfg.B_anchor) / cfg.tau_anchor

    # Respect domain boundaries smoothly
    for i in range(6):
        if B[i] <= cfg.clamp_min and dB[i] < 0.0:
            dB[i] = 0.0
        if B[i] >= cfg.clamp_max and dB[i] > 0.0:
            dB[i] = 0.0

    return dB