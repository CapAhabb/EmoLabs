"""Trajectory diagnostics, prediction error metrics, and information criteria."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def compute_sd(series: NDArray[np.float64]) -> NDArray[np.float64]:
    """Within-subject standard deviation per coordinate (Notes §6)."""
    if series.shape[0] < 2:
        return np.zeros(series.shape[1], dtype=np.float64)
    return np.std(series, axis=0, ddof=1)


def compute_rmssd(series: NDArray[np.float64]) -> NDArray[np.float64]:
    """Root Mean Square of Successive Differences per coordinate (Notes §6)."""
    if series.shape[0] < 2:
        return np.zeros(series.shape[1], dtype=np.float64)
    diffs = np.diff(series, axis=0)
    return np.sqrt(np.mean(diffs ** 2, axis=0))


def rmse(pred: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def mae(pred: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    return float(np.mean(np.abs(pred - target)))


def gaussian_aic_bic(
    pred: NDArray[np.float64],
    target: NDArray[np.float64],
    n_params: int,
) -> tuple[float, float]:
    """Gaussian-likelihood AIC and BIC under explicit i.i.d. N(0, sigma^2) residual assumption."""
    residuals = (pred - target).ravel()
    n = residuals.size
    if n == 0:
        return float("nan"), float("nan")
    rss = float(np.sum(residuals ** 2))
    sigma2 = max(rss / n, 1e-18)
    neg_log_lik = 0.5 * n * (np.log(2.0 * np.pi * sigma2) + 1.0)
    aic = 2.0 * n_params + 2.0 * neg_log_lik
    bic = n_params * np.log(n) + 2.0 * neg_log_lik
    return float(aic), float(bic)


def compute_trajectory_summary(E_hist: NDArray[np.float64], B_hist: NDArray[np.float64], P_hist: NDArray[np.float64]) -> dict:
    return {
        "n_steps": int(E_hist.shape[0]),
        "final_E": [float(x) for x in E_hist[-1]],
        "final_B": [float(x) for x in B_hist[-1]],
        "final_P": [float(x) for x in P_hist[-1]],
        "max_E": [float(x) for x in np.max(E_hist, axis=0)],
        "min_E": [float(x) for x in np.min(E_hist, axis=0)],
        "max_P": [float(x) for x in np.max(P_hist, axis=0)],
        "sd_E": [float(x) for x in compute_sd(E_hist)],
        "rmssd_E": [float(x) for x in compute_rmssd(E_hist)],
    }