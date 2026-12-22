"""Tests for baseline separation, gating, and domain bounds."""

import numpy as np

from emo_ai.baselines import BaselineConfig, BaselinePolicy, compute_baseline_derivative


def test_frozen_baseline_never_moves():
    cfg = BaselineConfig(policy=BaselinePolicy.FROZEN)
    dB = compute_baseline_derivative(
        E=np.ones(6), B=np.full(6, 0.2), permitted_for_baseline=True, baseline_dwell_time=1000.0, cfg=cfg
    )
    assert np.all(dB == 0.0)


def test_baseline_requires_dwell_and_permission():
    cfg = BaselineConfig(policy=BaselinePolicy.GATED_SLOW_EMA, min_dwell_time=30.0, min_displacement=0.10)
    E = np.full(6, 0.90)
    B = np.full(6, 0.20)
    # Insufficient dwell time -> 0
    assert np.all(compute_baseline_derivative(E, B, True, 10.0, cfg) == 0.0)
    # Unpermitted provenance -> 0
    assert np.all(compute_baseline_derivative(E, B, False, 100.0, cfg) == 0.0)
    # Permitted & dwelled -> slow positive drift
    dB = compute_baseline_derivative(E, B, True, 100.0, cfg)
    assert np.all(dB > 0.0) and np.all(dB < 0.01)


def test_baseline_respects_clamp_boundaries():
    cfg = BaselineConfig(policy=BaselinePolicy.GATED_SLOW_EMA, clamp_min=0.05, clamp_max=0.95, min_dwell_time=0.0)
    assert np.all(compute_baseline_derivative(np.ones(6), np.full(6, 0.95), True, 100.0, cfg) == 0.0)
    assert np.all(compute_baseline_derivative(np.zeros(6), np.full(6, 0.05), True, 100.0, cfg) == 0.0)