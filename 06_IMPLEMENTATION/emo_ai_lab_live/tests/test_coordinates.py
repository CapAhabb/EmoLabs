"""Tests for non-cancellation, boundary headroom handling, and corner sensitivity."""

import numpy as np
from hypothesis import given, strategies as st

from emo_ai.coordinates import (
    BoundaryPolicy,
    compute_axis_conflict,
    compute_non_destructive_net_summary,
    compute_relative_excursion,
)


def test_non_cancellation_opposing_coordinates():
    E = [0.85, 0.75, 0.10, 0.00, 0.60, 0.60]
    B = [0.20, 0.20, 0.20, 0.20, 0.20, 0.20]
    exc = compute_relative_excursion(E, B)
    conflict = compute_axis_conflict(E)
    net = compute_non_destructive_net_summary(E)

    # Opposing activations remain independently positive
    assert exc.R_pos[0] > 0.8 and exc.R_pos[1] > 0.68
    # Axis conflict separates (0.85, 0.75) from (0.10, 0.00) even though net is both +0.10
    assert np.isclose(net[0], 0.10) and np.isclose(net[1], 0.10)
    assert conflict[0] == 0.75 and conflict[1] == 0.00


def test_boundary_endpoints_no_nan_or_inf():
    for b_val in (0.0, 1.0):
        for e_val in (0.0, 0.5, 1.0):
            E = [e_val] * 6
            B = [b_val] * 6
            for policy in BoundaryPolicy:
                res = compute_relative_excursion(E, B, policy=policy)
                assert np.all(np.isfinite(res.D))
                assert np.all(np.isfinite(res.R_pos))
                assert np.all(np.isfinite(res.R_neg))
                assert np.all((res.R_pos >= 0.0) & (res.R_pos <= 1.0))
                assert np.all((res.R_neg >= 0.0) & (res.R_neg <= 1.0))

    res_top = compute_relative_excursion([1.0] * 6, [1.0] * 6, BoundaryPolicy.STRICT_EXACT)
    assert np.all(res_top.R_pos == 0.0) and np.all(res_top.zero_pos_headroom)

    res_bot = compute_relative_excursion([0.0] * 6, [0.0] * 6, BoundaryPolicy.STRICT_EXACT)
    assert np.all(res_bot.R_neg == 0.0) and np.all(res_bot.zero_neg_headroom)


def test_corner_gain_asymmetry_is_exposed():
    """Explicitly documents the known corner gain asymmetry of R_pos / R_neg near B -> 1."""
    res_up = compute_relative_excursion([0.99] * 6, [0.95] * 6, BoundaryPolicy.STRICT_EXACT)
    res_down = compute_relative_excursion([0.91] * 6, [0.95] * 6, BoundaryPolicy.STRICT_EXACT)
    # Same +-0.04 delta produces ~19x larger R_pos than R_neg
    ratio = res_up.R_pos[0] / res_down.R_neg[0]
    assert ratio > 18.0


@given(
    E=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False), min_size=6, max_size=6),
    B=st.lists(
        st.one_of(
            st.just(0.0),
            st.just(1.0),
            st.floats(min_value=0.0, max_value=1e-7, allow_nan=False),
            st.floats(min_value=1.0 - 1e-7, max_value=1.0, allow_nan=False),
            st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
        ),
        min_size=6,
        max_size=6,
    ),
)
def test_relative_excursion_bounded_and_finite_everywhere(E, B):
    for policy in BoundaryPolicy:
        res = compute_relative_excursion(E, B, policy=policy)
        assert np.all(np.isfinite(res.D))
        assert np.all((res.R_pos >= 0.0) & (res.R_pos <= 1.0))
        assert np.all((res.R_neg >= 0.0) & (res.R_neg <= 1.0))
        # Mutual exclusivity within a single coordinate's excursion from its own baseline
        assert np.all((res.R_pos == 0.0) | (res.R_neg == 0.0))