"""Canonical state definitions for the six-coordinate Emo-AI engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import numpy as np
from numpy.typing import NDArray

COORD_NAMES: tuple[str, ...] = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
AXIS_NAMES: tuple[str, ...] = ("X", "Y", "Z")
AXIS_PAIRS: tuple[tuple[int, int], ...] = ((0, 1), (2, 3), (4, 5))


class ArchitectureType(str, Enum):
    A = "A"       # Fixed-parameter 6-coordinate baseline
    B1 = "B1"     # Global scalar escalation P in [0, 1]
    B2 = "B2"     # 3 axis-level escalation states [P_X, P_Y, P_Z] in [0, 1]^3
    B3 = "B3"     # 6 directional escalation states P in [0, 1]^6
    C = "C"       # Hybrid continuous escalation P + discrete operating mode m in {0, 1}


def validate_vector6(vec: NDArray[np.float64] | list[float] | tuple[float, ...], name: str) -> NDArray[np.float64]:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (6,):
        raise ValueError(f"{name} must have shape (6,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf: {arr}")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} must lie in [0.0, 1.0]^6, got {arr}")
    return arr.copy()


@dataclass(frozen=True)
class EmoState:
    """Immutable snapshot of the full experimental state X(t) = (E(t), B(t), P(t), m(t))."""

    E: NDArray[np.float64]
    B: NDArray[np.float64]
    t: float = 0.0
    P: NDArray[np.float64] = field(default_factory=lambda: np.zeros(1, dtype=np.float64))
    mode: int = 0
    dwell_on_time: float = 0.0
    dwell_off_time: float = 0.0
    baseline_dwell_time: NDArray[np.float64] = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    epoch: int = 0
    sequence: int = 0

    def __post_init__(self) -> None:
        e_arr = validate_vector6(self.E, "E")
        b_arr = validate_vector6(self.B, "B")
        p_arr = np.asarray(self.P, dtype=np.float64).copy()
        if p_arr.ndim != 1 or p_arr.shape[0] not in (1, 3, 6):
            raise ValueError(f"P must have shape (1,), (3,), or (6,), got {p_arr.shape}")
        if not np.all(np.isfinite(p_arr)):
            raise ValueError(f"P contains NaN or Inf: {p_arr}")
        if np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
            raise ValueError(f"P must lie in [0.0, 1.0], got {p_arr}")
        if not np.isfinite(self.t) or self.t < 0.0:
            raise ValueError(f"t must be finite and >= 0, got {self.t}")
        if self.mode not in (0, 1):
            raise ValueError(f"mode must be 0 or 1, got {self.mode}")
        dwell = np.asarray(self.baseline_dwell_time, dtype=np.float64)
        if dwell.ndim == 0:
            dwell = np.full(6, float(dwell), dtype=np.float64)
        if dwell.shape != (6,) or not np.all(np.isfinite(dwell)) or np.any(dwell < 0.0):
            raise ValueError("baseline_dwell_time must be a finite non-negative scalar or shape (6,)")
        if self.dwell_on_time < 0.0 or self.dwell_off_time < 0.0:
            raise ValueError("hybrid dwell timers must be >= 0")
        object.__setattr__(self, "baseline_dwell_time", dwell.copy())

        object.__setattr__(self, "E", e_arr)
        object.__setattr__(self, "B", b_arr)
        object.__setattr__(self, "P", p_arr)

    @classmethod
    def create(
        cls,
        E: list[float] | NDArray[np.float64],
        B: list[float] | NDArray[np.float64],
        t: float = 0.0,
        P: list[float] | NDArray[np.float64] | float = 0.0,
        mode: int = 0,
        dwell_on_time: float = 0.0,
        dwell_off_time: float = 0.0,
        baseline_dwell_time: float | NDArray[np.float64] = 0.0,
        epoch: int = 0,
        sequence: int = 0,
    ) -> "EmoState":
        p_arr = np.array([P], dtype=np.float64) if np.isscalar(P) else np.asarray(P, dtype=np.float64)
        return cls(
            E=np.asarray(E, dtype=np.float64),
            B=np.asarray(B, dtype=np.float64),
            t=float(t),
            P=p_arr,
            mode=int(mode),
            dwell_on_time=float(dwell_on_time),
            dwell_off_time=float(dwell_off_time),
            baseline_dwell_time=np.asarray(baseline_dwell_time, dtype=np.float64),
            epoch=int(epoch),
            sequence=int(sequence),
        )


@dataclass(frozen=True)
class AffectSnapshot:
    """Atomic state digest preserving E, B, relative excursions, escalation, and provenance."""

    subject_id: str
    architecture: str
    t: float
    epoch: int
    sequence: int
    E: tuple[float, ...]
    B: tuple[float, ...]
    D: tuple[float, ...]
    R_pos: tuple[float, ...]
    R_neg: tuple[float, ...]
    axis_conflict: tuple[float, ...]
    P: tuple[float, ...]
    mode: int
    zero_pos_headroom: tuple[bool, ...]
    zero_neg_headroom: tuple[bool, ...]
    effective_impulse: tuple[float, ...]
    accepted_evidence_count: int
    rejected_uncorroborated_count: int
    spec_version: str = "0.1-audit-aligned"


def convert_state_for_arch(
    state: "EmoState", target_arch: ArchitectureType, *, p_policy: str = "zero"
) -> "EmoState":
    """Explicitly convert escalation dimensionality; never invoked by the runner."""
    dims = {ArchitectureType.A: 1, ArchitectureType.B1: 1, ArchitectureType.B2: 3,
            ArchitectureType.B3: 6, ArchitectureType.C: 1}
    target_dim = dims[target_arch]
    source = np.asarray(state.P, dtype=np.float64)
    if source.size == target_dim:
        p = source.copy()
    elif p_policy == "zero":
        p = np.zeros(target_dim, dtype=np.float64)
    elif p_policy == "mean":
        p = np.full(target_dim, float(np.mean(source)), dtype=np.float64)
    elif p_policy == "max":
        p = np.full(target_dim, float(np.max(source)), dtype=np.float64)
    elif p_policy == "broadcast" and source.size == 1:
        p = np.full(target_dim, float(source[0]), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported P conversion {source.shape} -> ({target_dim},) with policy {p_policy!r}")
    return EmoState(E=state.E, B=state.B, t=state.t, P=p,
                    mode=state.mode if target_arch == ArchitectureType.C else 0,
                    dwell_on_time=state.dwell_on_time if target_arch == ArchitectureType.C else 0.0,
                    dwell_off_time=state.dwell_off_time if target_arch == ArchitectureType.C else 0.0,
                    baseline_dwell_time=state.baseline_dwell_time, epoch=state.epoch,
                    sequence=state.sequence)