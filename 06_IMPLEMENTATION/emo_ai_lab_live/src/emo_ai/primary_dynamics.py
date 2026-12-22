"""Primary six-coordinate dynamical system (Architecture A baseline engine)."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PrimaryConfig:
    """Parameters governing the six-coordinate primary activation E(t) in [0, 1]^6."""

    lambda_0: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 0.05, dtype=np.float64))
    kappa_0: NDArray[np.float64] = field(default_factory=lambda: np.full(6, 0.20, dtype=np.float64))
    beta_coupling: NDArray[np.float64] = field(default_factory=lambda: np.zeros((6, 6), dtype=np.float64))

    def __post_init__(self) -> None:
        lam = np.asarray(self.lambda_0, dtype=np.float64).copy()
        kap = np.asarray(self.kappa_0, dtype=np.float64).copy()
        beta = np.asarray(self.beta_coupling, dtype=np.float64).copy()
        if lam.shape != (6,) or np.any(lam <= 0.0) or not np.all(np.isfinite(lam)):
            raise ValueError(f"lambda_0 must be finite positive shape (6,), got {lam}")
        if kap.shape != (6,) or np.any(kap < 0.0) or not np.all(np.isfinite(kap)):
            raise ValueError(f"kappa_0 must be finite non-negative shape (6,), got {kap}")
        if beta.shape != (6, 6) or not np.all(np.isfinite(beta)):
            raise ValueError(f"beta_coupling must be finite shape (6, 6), got {beta.shape}")
        np.fill_diagonal(beta, 0.0)
        object.__setattr__(self, "lambda_0", lam)
        object.__setattr__(self, "kappa_0", kap)
        object.__setattr__(self, "beta_coupling", beta)


def primary_derivative(
    E: NDArray[np.float64],
    B: NDArray[np.float64],
    u: NDArray[np.float64],
    lam: NDArray[np.float64],
    kap: NDArray[np.float64],
    beta_coupling: NDArray[np.float64] | None = None,
    B_eff_override: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute dE/dt keeping E(t) strictly positively invariant in [0, 1]^6."""
    target_B = B if B_eff_override is None else B_eff_override
    dE = -lam * (E - target_B) + kap * u * (1.0 - E)
    if beta_coupling is not None and np.any(beta_coupling != 0.0):
        pos_part = np.maximum(beta_coupling, 0.0) @ E
        neg_part = np.minimum(beta_coupling, 0.0) @ E  # negative values -> suppress E proportional to E
        dE += pos_part * (1.0 - E) + neg_part * E
    return dE


def exact_primary_step(
    E: NDArray[np.float64],
    B: NDArray[np.float64],
    u: NDArray[np.float64],
    dt: float,
    lam: NDArray[np.float64],
    kap: NDArray[np.float64],
    B_eff_override: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Exact analytical solution for piecewise-constant (B, u, lam, kap) over dt when beta == 0."""
    if dt < 0.0:
        raise ValueError(f"dt must be >= 0, got {dt}")
    if dt == 0.0:
        return E.copy()
    target_B = B if B_eff_override is None else B_eff_override
    k_eff = lam + kap * u
    # Since lam > 0 and kap, u >= 0, k_eff > 0 always
    E_star = (lam * target_B + kap * u) / k_eff
    next_E = E_star + (E - E_star) * np.exp(-k_eff * dt)
    return np.clip(next_E, 0.0, 1.0)