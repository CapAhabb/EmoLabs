"""Coordinate displacement, headroom normalization, and non-cancellation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import numpy as np
from numpy.typing import NDArray

from .state import AXIS_PAIRS, validate_vector6


class BoundaryPolicy(str, Enum):
    """Explicitly isolates UNRESOLVED-01 boundary behavior at B_i in {0, 1}."""

    STRICT_EXACT = "strict_exact"
    CLAMPED_BASELINE = "clamped_baseline"
    EPSILON_REGULARIZED = "epsilon_regularized"


@dataclass(frozen=True)
class RelativeExcursion:
    """Non-canceling relative displacement outputs for the six directional coordinates."""

    D: NDArray[np.float64]
    R_pos: NDArray[np.float64]
    R_neg: NDArray[np.float64]
    signed_within_coord: NDArray[np.float64]
    zero_pos_headroom: NDArray[np.bool_]
    zero_neg_headroom: NDArray[np.bool_]
    effective_B: NDArray[np.float64]


def compute_relative_excursion(
    E: NDArray[np.float64] | list[float],
    B: NDArray[np.float64] | list[float],
    policy: BoundaryPolicy = BoundaryPolicy.STRICT_EXACT,
    clamp_min: float = 0.05,
    clamp_max: float = 0.95,
    eps: float = 1e-6,
) -> RelativeExcursion:
    """Compute D_i = E_i - B_i and directional headroom ratios R_i^+, R_i^-.

    Boundary rules (never returning NaN or Inf):
    - Under STRICT_EXACT:
      * At B_i == 1.0, positive headroom (1 - B_i) is zero -> R_i^+ = 0.0 and zero_pos_headroom[i] = True.
      * At B_i == 0.0, negative headroom B_i is zero -> R_i^- = 0.0 and zero_neg_headroom[i] = True.
    - Under CLAMPED_BASELINE: B_eff = clip(B, clamp_min, clamp_max) before dividing.
    - Under EPSILON_REGULARIZED: denominators become max(1 - B_i, eps) and max(B_i, eps), clipped to [0, 1].
    """
    e_arr = validate_vector6(E, "E")
    b_arr = validate_vector6(B, "B")

    if policy == BoundaryPolicy.CLAMPED_BASELINE:
        if not (0.0 < clamp_min < clamp_max < 1.0):
            raise ValueError("clamp_min and clamp_max must satisfy 0 < clamp_min < clamp_max < 1")
        b_eff = np.clip(b_arr, clamp_min, clamp_max)
    else:
        b_eff = b_arr

    D = e_arr - b_eff
    R_pos = np.zeros(6, dtype=np.float64)
    R_neg = np.zeros(6, dtype=np.float64)

    zero_pos = b_eff >= 1.0 - 1e-15 if policy == BoundaryPolicy.STRICT_EXACT else np.zeros(6, dtype=bool)
    zero_neg = b_eff <= 1e-15 if policy == BoundaryPolicy.STRICT_EXACT else np.zeros(6, dtype=bool)

    for i in range(6):
        diff = D[i]
        if diff > 0.0:
            if policy == BoundaryPolicy.STRICT_EXACT:
                denom = 1.0 - b_eff[i]
                if denom <= 1e-15:
                    R_pos[i] = 0.0
                    zero_pos[i] = True
                else:
                    R_pos[i] = min(1.0, diff / denom)
            elif policy == BoundaryPolicy.CLAMPED_BASELINE:
                R_pos[i] = min(1.0, diff / (1.0 - b_eff[i]))
            elif policy == BoundaryPolicy.EPSILON_REGULARIZED:
                R_pos[i] = min(1.0, diff / max(1.0 - b_eff[i], eps))
        elif diff < 0.0:
            if policy == BoundaryPolicy.STRICT_EXACT:
                denom = b_eff[i]
                if denom <= 1e-15:
                    R_neg[i] = 0.0
                    zero_neg[i] = True
                else:
                    R_neg[i] = min(1.0, (-diff) / denom)
            elif policy == BoundaryPolicy.CLAMPED_BASELINE:
                R_neg[i] = min(1.0, (-diff) / b_eff[i])
            elif policy == BoundaryPolicy.EPSILON_REGULARIZED:
                R_neg[i] = min(1.0, (-diff) / max(b_eff[i], eps))

    signed_within = R_pos - R_neg

    assert np.all(np.isfinite(D))
    assert np.all(np.isfinite(R_pos)) and np.all((R_pos >= 0.0) & (R_pos <= 1.0))
    assert np.all(np.isfinite(R_neg)) and np.all((R_neg >= 0.0) & (R_neg <= 1.0))

    return RelativeExcursion(
        D=D,
        R_pos=R_pos,
        R_neg=R_neg,
        signed_within_coord=signed_within,
        zero_pos_headroom=zero_pos,
        zero_neg_headroom=zero_neg,
        effective_B=b_eff,
    )


def compute_axis_conflict(E: NDArray[np.float64] | list[float]) -> NDArray[np.float64]:
    """Simultaneous opposing-pole activation C_k = min(E_+k, E_-k) for k in {X, Y, Z}."""
    e_arr = validate_vector6(E, "E")
    return np.array([min(e_arr[p], e_arr[n]) for p, n in AXIS_PAIRS], dtype=np.float64)


def compute_non_destructive_net_summary(E: NDArray[np.float64] | list[float]) -> NDArray[np.float64]:
    """Read-only diagnostic summary S_k = E_+k - E_-k. Never feeds back into state dynamics."""
    e_arr = validate_vector6(E, "E")
    return np.array([e_arr[p] - e_arr[n] for p, n in AXIS_PAIRS], dtype=np.float64)