"""Tests for six-coordinate EmoState integrity, immutability, and domain validation."""

import numpy as np
import pytest
from hypothesis import given, strategies as st

from emo_ai.state import EmoState, COORD_NAMES, AXIS_PAIRS


def test_six_coordinate_canonical_shape():
    assert len(COORD_NAMES) == 6
    assert len(AXIS_PAIRS) == 3
    st0 = EmoState.create(E=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], B=[0.2] * 6)
    assert st0.E.shape == (6,)
    assert st0.B.shape == (6,)
    assert st0.P.shape == (1,)


@pytest.mark.parametrize("bad_vec", [
    [0.0] * 5,
    [0.0] * 12,
    [-0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
    [1.01, 0.0, 0.0, 0.0, 0.0, 0.0],
    [float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0],
    [float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0],
])
def test_invalid_primary_vectors_rejected(bad_vec):
    with pytest.raises(ValueError):
        EmoState.create(E=bad_vec, B=[0.5] * 6)


@given(
    E=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False), min_size=6, max_size=6),
    B=st.lists(st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False), min_size=6, max_size=6),
)
def test_state_defensive_copy_and_immutability(E, B):
    e_np = np.array(E, dtype=np.float64)
    b_np = np.array(B, dtype=np.float64)
    state = EmoState.create(E=e_np, B=b_np)
    e_np[0] = 0.0 if e_np[0] > 0.5 else 1.0
    assert not np.array_equal(state.E, e_np)
    assert np.all(np.isfinite(state.E)) and np.all(np.isfinite(state.B))