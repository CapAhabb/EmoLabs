"""Tests for Architecture A primary-state dynamics."""

import numpy as np
from hypothesis import given, strategies as st

from emo_ai.primary_dynamics import PrimaryConfig, exact_primary_step, primary_derivative


def test_no_input_recovery_monotone_to_baseline():
    cfg = PrimaryConfig(lambda_0=np.full(6, 0.1), kappa_0=np.full(6, 0.2))
    E = np.array([0.9, 0.8, 0.1, 0.2, 0.5, 0.0])
    B = np.full(6, 0.3)
    u = np.zeros(6)
    e_1 = exact_primary_step(E, B, u, dt=10.0, lam=cfg.lambda_0, kap=cfg.kappa_0)
    e_2 = exact_primary_step(e_1, B, u, dt=10.0, lam=cfg.lambda_0, kap=cfg.kappa_0)
    assert np.all(np.abs(e_2 - B) < np.abs(e_1 - B))
    # Opposing coordinates remain independent
    assert e_2[0] > B[0] and e_2[1] > B[1]


@given(
    E=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False), min_size=6, max_size=6),
    B=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False), min_size=6, max_size=6),
    u=st.lists(st.floats(min_value=0.0, max_value=5.0, allow_nan=False), min_size=6, max_size=6),
    dt=st.floats(min_value=0.0, max_value=3600.0, allow_nan=False),
)
def test_exact_primary_step_always_in_unit_hypercube(E, B, u, dt):
    cfg = PrimaryConfig()
    res = exact_primary_step(
        np.array(E), np.array(B), np.array(u), dt=dt, lam=cfg.lambda_0, kap=cfg.kappa_0
    )
    assert np.all(np.isfinite(res))
    assert np.all((res >= 0.0) & (res <= 1.0))


def test_negative_coupling_stays_nonnegative_at_zero():
    beta = np.full((6, 6), -0.5)
    np.fill_diagonal(beta, 0.0)
    dE = primary_derivative(
        E=np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        B=np.zeros(6),
        u=np.zeros(6),
        lam=np.full(6, 0.1),
        kap=np.full(6, 0.2),
        beta_coupling=beta,
    )
    assert dE[0] >= 0.0