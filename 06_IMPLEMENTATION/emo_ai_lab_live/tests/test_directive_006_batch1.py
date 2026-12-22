"""Directive 006.1 — Regression tests for authorized Batch 1 corrections (B1.1–B1.4)."""

from __future__ import annotations

import numpy as np
import pytest

from emo_ai.baselines import BaselineConfig, BaselinePolicy
from emo_ai.coordinates import BoundaryPolicy
from emo_ai.escalation import EscalationConfig
from emo_ai.integration import IntegrationDiagnostics, IntegrationMethod, integrate_step
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.provenance import EvidenceType, ObservationEvent, SourceType
from emo_ai.simulation import SimulationConfig, build_time_grid, run_simulation
from emo_ai.state import ArchitectureType, EmoState
from experiments.excitation_protocols import build_excitation_library


ALL_METHODS = (
    IntegrationMethod.EULER,
    IntegrationMethod.EXACT,
    IntegrationMethod.RK4,
    IntegrationMethod.RK45,
)


def _trusted_event(t_start: float, t_end: float, amp: float = 0.7, coord: int = 0) -> ObservationEvent:
    mag = [0.0] * 6
    mag[coord] = amp
    return ObservationEvent(
        t_start=t_start,
        t_end=t_end,
        source_type=SourceType.EXTERNAL_OBSERVED,
        evidence_type=EvidenceType.SENSOR,
        raw_appraisal=(mag[0], mag[1], mag[2], mag[3], mag[4], mag[5]),
        corroborated=True,
    )


def test_custom_times_includes_event_boundaries() -> None:
    """B1.1: custom_times merges in-range rounded event start/end points while keeping custom samples."""
    ev_in = _trusted_event(2.1, 2.9, amp=0.8)
    ev_cross = _trusted_event(8.0, 15.0, amp=0.6)
    ev_zero = _trusted_event(4.0, 4.0, amp=0.5)
    ev_out = _trusted_event(12.0, 14.0, amp=0.5)
    events = [ev_in, ev_cross, ev_zero, ev_out]

    custom = [0.0, 2.0, 5.0, 10.0]
    grid = build_time_grid(duration=10.0, dt=1.0, events=events, custom_times=custom)
    assert grid == sorted(set(grid))
    for expected in (0.0, 2.0, 2.1, 2.9, 4.0, 5.0, 8.0, 10.0):
        assert expected in grid
    assert 12.0 not in grid
    assert 14.0 not in grid
    assert 15.0 not in grid

    # Uniform grid behavior remains intact
    ugrid = build_time_grid(duration=10.0, dt=2.0, events=[ev_in, ev_cross], custom_times=None)
    for expected in (0.0, 2.0, 2.1, 2.9, 4.0, 6.0, 8.0, 10.0):
        assert expected in ugrid

    init = EmoState.create(E=[0.2] * 6, B=[0.2] * 6, P=0.0)
    cfg = SimulationConfig(
        architecture=ArchitectureType.A,
        baseline=BaselineConfig(policy=BaselinePolicy.FROZEN),
        integration_method=IntegrationMethod.RK45,
        dt=1.0,
    )
    res_custom = run_simulation(init, [ev_in, ev_cross], duration=10.0, cfg=cfg, custom_times=custom)
    res_uniform = run_simulation(init, [ev_in, ev_cross], duration=10.0, cfg=cfg, custom_times=None)

    assert res_custom.snapshots[-1].accepted_evidence_count > 0
    assert np.allclose(res_custom.final_state.E, res_uniform.final_state.E, atol=1e-6)


def test_p7_irregular_timing_captures_all_five_events() -> None:
    """B1.1: P7_IRREGULAR_TIMING hits all 5 events and matches explicit custom+boundary grid."""
    p7 = next(p for p in build_excitation_library() if p.protocol_id == "P7_IRREGULAR_TIMING")
    assert len(p7.events) == 5

    cfg = SimulationConfig(
        architecture=ArchitectureType.B1,
        integration_method=IntegrationMethod.RK45,
        dt=1.0,
    )
    res_auto = run_simulation(p7.initial_state, p7.events, duration=p7.duration, cfg=cfg, custom_times=p7.sample_times)

    explicit_times = sorted(
        {
            0.0,
            *[float(t) for t in p7.sample_times if 0.0 <= t <= p7.duration],
            *[round(ev.t_start, 10) for ev in p7.events if 0.0 <= ev.t_start <= p7.duration],
            *[round(ev.t_end, 10) for ev in p7.events if 0.0 <= ev.t_end <= p7.duration],
            float(p7.duration),
        }
    )
    res_explicit = run_simulation(p7.initial_state, p7.events, duration=p7.duration, cfg=cfg, custom_times=explicit_times)

    assert np.array_equal(res_auto.t_hist, res_explicit.t_hist)
    assert np.array_equal(res_auto.E_hist, res_explicit.E_hist)
    assert np.array_equal(res_auto.B_hist, res_explicit.B_hist)
    assert np.array_equal(res_auto.P_hist, res_explicit.P_hist)

    # Verify every event covers at least one midpoint step
    mids = 0.5 * (res_auto.t_hist[:-1] + res_auto.t_hist[1:])
    for ev in p7.events:
        hits = np.sum((mids >= ev.t_start) & (mids <= ev.t_end))
        assert hits >= 1, f"Event [{ev.t_start}, {ev.t_end}] had zero midpoint hits"


@pytest.mark.parametrize("method", ALL_METHODS)
def test_baseline_dwell_no_double_advance_across_solvers(method: IntegrationMethod) -> None:
    """B1.2: Step-level dwell gate is held constant across solver substeps (no double advancement)."""
    base_cfg = BaselineConfig(policy=BaselinePolicy.GATED_SLOW_EMA, min_dwell_time=30.0, min_displacement=0.10, tau_B=np.full(6, 50.0))
    init = EmoState.create(E=[0.8, 0.2, 0.2, 0.2, 0.2, 0.2], B=[0.2] * 6, P=0.0, baseline_dwell_time=25.0)
    ev = _trusted_event(0.0, 4.0, amp=0.5)
    cfg = SimulationConfig(
        architecture=ArchitectureType.A,
        baseline=base_cfg,
        integration_method=method,
        dt=4.0,
    )
    # end_dw = 25.0 + 4.0 = 29.0 < 30.0 -> baseline must NOT drift under any solver
    res = run_simulation(init, [ev], duration=4.0, cfg=cfg)
    assert res.final_state.baseline_dwell_time[0] == pytest.approx(29.0)
    assert np.all(res.final_state.baseline_dwell_time[1:] == 0.0)
    assert res.final_state.B[0] == pytest.approx(0.2, abs=0.0)

    # Direct integrate_step check below threshold (26.0 < 30.0 even though 26+4 == 30)
    diag = IntegrationDiagnostics()
    _, B_below, _ = integrate_step(
        init.E, init.B, init.P, 4.0, np.zeros(6),
        ArchitectureType.A, 0, False, True, 26.0,
        PrimaryConfig(), base_cfg, EscalationConfig(),
        BoundaryPolicy.STRICT_EXACT, method, diag,
    )
    assert B_below[0] == pytest.approx(0.2, abs=0.0)

    # Direct integrate_step check straddling 29.999 with dt=1.0 stays gated off
    diag2 = IntegrationDiagnostics()
    _, B_straddle, _ = integrate_step(
        init.E, init.B, init.P, 1.0, np.zeros(6),
        ArchitectureType.A, 0, False, True, 29.999,
        PrimaryConfig(), base_cfg, EscalationConfig(),
        BoundaryPolicy.STRICT_EXACT, method, diag2,
    )
    assert B_straddle[0] == pytest.approx(0.2, abs=0.0)

    # Direct integrate_step check at threshold (30.0 >= 30.0) drifts upward
    diag3 = IntegrationDiagnostics()
    _, B_at, _ = integrate_step(
        init.E, init.B, init.P, 1.0, np.zeros(6),
        ArchitectureType.A, 0, False, True, 30.0,
        PrimaryConfig(), base_cfg, EscalationConfig(),
        BoundaryPolicy.STRICT_EXACT, method, diag3,
    )
    assert B_at[0] > 0.2


def test_baseline_dwell_multistep_rk4_rk45_aligned() -> None:
    """B1.2: Multi-step B1 run has identical baseline drift onset step across EULER/EXACT/RK4/RK45."""
    base_cfg = BaselineConfig(policy=BaselinePolicy.GATED_SLOW_EMA, min_dwell_time=30.0, min_displacement=0.10, tau_B=np.full(6, 50.0))
    init = EmoState.create(E=[0.7, 0.2, 0.2, 0.2, 0.2, 0.2], B=[0.2] * 6, P=0.0)
    ev = _trusted_event(0.0, 35.0, amp=0.8)

    onset_steps: dict[str, int] = {}
    for method in ALL_METHODS:
        cfg = SimulationConfig(
            architecture=ArchitectureType.B1,
            baseline=base_cfg,
            integration_method=method,
            dt=1.0,
        )
        res = run_simulation(init, [ev], duration=60.0, cfg=cfg)
        moved = np.where(res.B_hist[:, 0] > 0.2)[0]
        assert len(moved) > 0
        onset_steps[method.value] = int(moved[0])

    assert len(set(onset_steps.values())) == 1, f"Mismatched drift onset steps: {onset_steps}"


def test_exact_fallback_diagnostics_recorded_once() -> None:
    """B1.3: EXACT->RK4 fallback logs note exactly once per IntegrationDiagnostics and matches RK4."""
    beta = np.zeros((6, 6), dtype=np.float64)
    beta[0, 1] = 0.05
    p_cfg_coupled = PrimaryConfig(beta_coupling=beta)
    E = np.array([0.4, 0.6, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
    B = np.full(6, 0.2, dtype=np.float64)
    P = np.array([0.2], dtype=np.float64)
    u = np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    diag_exact = IntegrationDiagnostics()
    diag_rk4 = IntegrationDiagnostics()
    out_exact = None
    out_rk4 = None
    for _ in range(3):
        out_exact = integrate_step(
            E, B, P, 1.0, u,
            ArchitectureType.A, 0, True, False, 0.0,
            p_cfg_coupled, BaselineConfig(policy=BaselinePolicy.FROZEN), EscalationConfig(),
            BoundaryPolicy.STRICT_EXACT, IntegrationMethod.EXACT, diag_exact,
        )
        out_rk4 = integrate_step(
            E, B, P, 1.0, u,
            ArchitectureType.A, 0, True, False, 0.0,
            p_cfg_coupled, BaselineConfig(policy=BaselinePolicy.FROZEN), EscalationConfig(),
            BoundaryPolicy.STRICT_EXACT, IntegrationMethod.RK4, diag_rk4,
        )

    assert len(diag_exact.notes) == 1
    assert "RK4" in diag_exact.notes[0]
    assert "beta_eff" in diag_exact.notes[0]
    for a, b in zip(out_exact, out_rk4):
        assert np.allclose(a, b, atol=0.0, rtol=0.0)

    # Arch C mode=1 coupling trigger
    m1_c = np.zeros((6, 6), dtype=np.float64)
    m1_c[0, 1] = 0.05
    e_cfg_c = EscalationConfig(mode1_coupling=m1_c)
    diag_c = IntegrationDiagnostics()
    integrate_step(
        E, B, P, 1.0, u,
        ArchitectureType.C, 1, True, False, 0.0,
        PrimaryConfig(), BaselineConfig(policy=BaselinePolicy.FROZEN), e_cfg_c,
        BoundaryPolicy.STRICT_EXACT, IntegrationMethod.EXACT, diag_c,
    )
    integrate_step(
        E, B, P, 1.0, u,
        ArchitectureType.C, 1, True, False, 0.0,
        PrimaryConfig(), BaselineConfig(policy=BaselinePolicy.FROZEN), e_cfg_c,
        BoundaryPolicy.STRICT_EXACT, IntegrationMethod.EXACT, diag_c,
    )
    assert len(diag_c.notes) == 1
    assert "EXACT fell back to RK4" in diag_c.notes[0]


@pytest.mark.parametrize("bad_dt", [-1.0, -5.0, float("nan"), float("inf"), float("-inf")])
def test_negative_and_non_finite_dt_rejected(bad_dt: float) -> None:
    """B1.4A: Negative and non-finite dt raise ValueError."""
    E = np.full(6, 0.2, dtype=np.float64)
    B = np.full(6, 0.2, dtype=np.float64)
    P = np.array([0.1], dtype=np.float64)
    diag = IntegrationDiagnostics()
    with pytest.raises(ValueError, match="dt"):
        integrate_step(
            E, B, P, bad_dt, np.zeros(6),
            ArchitectureType.B1, 0, True, False, 0.0,
            PrimaryConfig(), BaselineConfig(policy=BaselinePolicy.FROZEN), EscalationConfig(),
            BoundaryPolicy.STRICT_EXACT, IntegrationMethod.RK4, diag,
        )


@pytest.mark.parametrize("method", ALL_METHODS)
def test_zero_dt_noop(method: IntegrationMethod) -> None:
    """B1.4A: dt == 0.0 returns unchanged copies without modifying diagnostics."""
    E = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float64)
    B = np.full(6, 0.2, dtype=np.float64)
    P = np.array([0.3], dtype=np.float64)
    diag = IntegrationDiagnostics()
    En, Bn, Pn = integrate_step(
        E, B, P, 0.0, np.zeros(6),
        ArchitectureType.B1, 0, True, False, 0.0,
        PrimaryConfig(), BaselineConfig(policy=BaselinePolicy.FROZEN), EscalationConfig(),
        BoundaryPolicy.STRICT_EXACT, method, diag,
    )
    assert np.array_equal(En, E)
    assert np.array_equal(Bn, B)
    assert np.array_equal(Pn, P)
    assert En is not E and Bn is not B and Pn is not P
    assert diag.clip_events == 0
    assert diag.non_finite_events == 0


@pytest.mark.parametrize("method", ALL_METHODS)
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_u_increments_counter_all_solvers(method: IntegrationMethod, bad_val: float) -> None:
    """B1.4B: Non-finite u increments diag.non_finite_events and raises FloatingPointError for all solvers."""
    E = np.full(6, 0.2, dtype=np.float64)
    B = np.full(6, 0.2, dtype=np.float64)
    P = np.array([0.1], dtype=np.float64)
    u_bad = np.array([0.0, bad_val, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    diag = IntegrationDiagnostics()
    with pytest.raises(FloatingPointError):
        integrate_step(
            E, B, P, 1.0, u_bad,
            ArchitectureType.B1, 0, True, False, 0.0,
            PrimaryConfig(), BaselineConfig(policy=BaselinePolicy.FROZEN), EscalationConfig(),
            BoundaryPolicy.STRICT_EXACT, method, diag,
        )
    assert diag.non_finite_events == 1


@pytest.mark.parametrize("bad_u", [np.zeros(5), np.zeros((6, 1)), ["a"] * 6, np.zeros(6, dtype=np.complex128)])
def test_invalid_u_shape_or_type_raises_value_error(bad_u: object) -> None:
    """B1.4B: Wrong shape or non-real type raises ValueError independently of finiteness checks."""
    E = np.full(6, 0.2, dtype=np.float64)
    B = np.full(6, 0.2, dtype=np.float64)
    P = np.array([0.1], dtype=np.float64)
    diag = IntegrationDiagnostics()
    with pytest.raises(ValueError):
        integrate_step(
            E, B, P, 1.0, bad_u,  # type: ignore[arg-type]
            ArchitectureType.B1, 0, True, False, 0.0,
            PrimaryConfig(), BaselineConfig(policy=BaselinePolicy.FROZEN), EscalationConfig(),
            BoundaryPolicy.STRICT_EXACT, IntegrationMethod.EULER, diag,
        )
    assert diag.non_finite_events == 0


def test_clip_diagnostics_include_B_and_P() -> None:
    """B1.4C: Clip detection includes B_next and notes report E, B, and P min/max bounds."""
    # Euler B overshoot: E=0.94, B=0.2, tau_B=10, dt=50 -> dB=0.074 -> B_raw=3.90 -> clipped to 1.0
    E_b = np.array([0.94, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
    B_b = np.full(6, 0.2, dtype=np.float64)
    P_b = np.array([0.0], dtype=np.float64)
    base_cfg = BaselineConfig(policy=BaselinePolicy.GATED_SLOW_EMA, tau_B=np.full(6, 10.0), min_dwell_time=0.0, min_displacement=0.1, clamp_max=0.95)
    diag_b = IntegrationDiagnostics()
    _, B_next, _ = integrate_step(
        E_b, B_b, P_b, 50.0, np.zeros(6),
        ArchitectureType.A, 0, False, True, 10.0,
        PrimaryConfig(lambda_0=np.full(6, 0.001)), base_cfg, EscalationConfig(),
        BoundaryPolicy.STRICT_EXACT, IntegrationMethod.EULER, diag_b,
    )
    assert diag_b.clip_events == 1
    assert len(diag_b.notes) == 1
    note_b = diag_b.notes[0]
    for token in ("max_E=", "min_E=", "max_B=", "min_B=", "max_P=", "min_P="):
        assert token in note_b
    # P2: adaptive baseline is hard-clamped to configured clamp_max, not merely [0, 1].
    assert B_next[0] == pytest.approx(0.95)
    assert "adaptive baseline clamp=[0.050000, 0.950000]" in diag_b.notes[0]

    # Euler P overshoot: P=0.8, alpha_down=0.005, dt=500 -> P_raw=-1.20 -> clipped to 0.0
    E_p = np.full(6, 0.2, dtype=np.float64)
    B_p = np.full(6, 0.2, dtype=np.float64)
    P_p = np.array([0.8], dtype=np.float64)
    diag_p = IntegrationDiagnostics()
    _, _, P_next = integrate_step(
        E_p, B_p, P_p, 500.0, np.zeros(6),
        ArchitectureType.B1, 0, False, False, 0.0,
        PrimaryConfig(), BaselineConfig(policy=BaselinePolicy.FROZEN), EscalationConfig(alpha_down=0.005),
        BoundaryPolicy.STRICT_EXACT, IntegrationMethod.EULER, diag_p,
    )
    assert diag_p.clip_events == 1
    assert len(diag_p.notes) == 1
    note_p = diag_p.notes[0]
    for token in ("max_E=", "min_E=", "max_B=", "min_B=", "max_P=", "min_P="):
        assert token in note_p
    assert P_next[0] == pytest.approx(0.0)