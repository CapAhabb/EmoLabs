"""Simulation runner preserving atomic snapshots and full reproducibility metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib.metadata
import pathlib
import platform
import subprocess
import time
from functools import lru_cache
import numpy as np
from numpy.typing import NDArray

from .state import AffectSnapshot, ArchitectureType, EmoState
from .coordinates import BoundaryPolicy, compute_axis_conflict, compute_relative_excursion
from .provenance import ObservationEvent, ProvenancePolicy, evaluate_provenance_gate
from .baselines import BaselineConfig
from .primary_dynamics import PrimaryConfig
from .escalation import EscalationConfig, escalation_dim, update_hybrid_mode
from .integration import IntegrationDiagnostics, IntegrationMethod, integrate_step


@dataclass(frozen=True)
class SimulationConfig:
    architecture: ArchitectureType = ArchitectureType.A
    primary: PrimaryConfig = field(default_factory=PrimaryConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    escalation: EscalationConfig = field(default_factory=EscalationConfig)
    boundary_policy: BoundaryPolicy | None = None
    provenance_policy: ProvenancePolicy = ProvenancePolicy.STRICT_CORROBORATED
    integration_method: IntegrationMethod = IntegrationMethod.RK4
    dt: float = 1.0
    seed: int = 0
    subject_id: str = "subject_0"

    def __post_init__(self) -> None:
        if self.boundary_policy is None:
            default_policy = (
                BoundaryPolicy.STRICT_EXACT
                if self.architecture == ArchitectureType.A
                else BoundaryPolicy.CLAMPED_BASELINE
            )
            object.__setattr__(self, "boundary_policy", default_policy)


@dataclass
class SimulationResult:
    snapshots: list[AffectSnapshot]
    E_hist: NDArray[np.float64]
    B_hist: NDArray[np.float64]
    P_hist: NDArray[np.float64]
    mode_hist: NDArray[np.int64]
    t_hist: NDArray[np.float64]
    diagnostics: IntegrationDiagnostics
    wall_time_sec: float
    final_state: EmoState
    config: SimulationConfig | None = None
    events: tuple[ObservationEvent, ...] = ()
    custom_times: tuple[float, ...] | None = None
    reproducibility: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def get_reproducibility_metadata() -> dict:
    src_dir = pathlib.Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    for p in sorted(src_dir.glob("*.py")):
        hasher.update(p.name.encode())
        hasher.update(p.read_bytes())

    git_commit = "no_git_repo"
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(src_dir.parent.parent),
            capture_output=True,
            text=True,
            timeout=2,
        )
        if res.returncode == 0:
            git_commit = res.stdout.strip()
    except Exception:
        pass

    deps = {}
    for pkg in ("numpy", "scipy", "hypothesis", "pytest", "SALib", "PyYAML", "matplotlib"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            deps[pkg] = "not_installed"

    return {
        "python_version": platform.python_version(),
        "git_commit": git_commit,
        "engine_sha256": hasher.hexdigest()[:16],
        "spec_version": "0.1-audit-aligned",
        "dependencies": deps,
    }


def _make_snapshot(
    subject_id: str,
    arch: ArchitectureType,
    state: EmoState,
    u: NDArray[np.float64],
    boundary_policy: BoundaryPolicy,
    accepted_count: int,
    rejected_count: int,
    clamp_min: float = 0.05,
    clamp_max: float = 0.95,
) -> AffectSnapshot:
    exc = compute_relative_excursion(
        state.E, state.B, policy=boundary_policy,
        clamp_min=clamp_min, clamp_max=clamp_max,
    )
    conflict = compute_axis_conflict(state.E)
    return AffectSnapshot(
        subject_id=subject_id,
        architecture=arch.value,
        t=state.t,
        epoch=state.epoch,
        sequence=state.sequence,
        E=tuple(float(x) for x in state.E),
        B=tuple(float(x) for x in state.B),
        D=tuple(float(x) for x in exc.D),
        R_pos=tuple(float(x) for x in exc.R_pos),
        R_neg=tuple(float(x) for x in exc.R_neg),
        axis_conflict=tuple(float(x) for x in conflict),
        P=tuple(float(x) for x in state.P),
        mode=state.mode,
        zero_pos_headroom=tuple(bool(x) for x in exc.zero_pos_headroom),
        zero_neg_headroom=tuple(bool(x) for x in exc.zero_neg_headroom),
        effective_impulse=tuple(float(x) for x in u),
        accepted_evidence_count=accepted_count,
        rejected_uncorroborated_count=rejected_count,
    )


def build_time_grid(duration: float, dt: float, events: list[ObservationEvent], custom_times: list[float] | None = None) -> list[float]:
    if custom_times is not None:
        grid = {0.0, *[float(t) for t in custom_times if 0.0 <= t <= duration], float(duration)}
    else:
        n_steps = max(1, int(np.ceil(duration / dt)))
        grid = {round(min(k * dt, duration), 10) for k in range(n_steps + 1)}
        grid.add(round(duration, 10))
    for ev in events:
        if 0.0 <= ev.t_start <= duration:
            grid.add(round(ev.t_start, 10))
        if 0.0 <= ev.t_end <= duration:
            grid.add(round(ev.t_end, 10))
    return sorted(grid)


def run_simulation(
    initial_state: EmoState,
    events: list[ObservationEvent],
    duration: float,
    cfg: SimulationConfig,
    custom_times: list[float] | None = None,
    resume: bool = False,
) -> SimulationResult:
    """Run a fresh episode by default; resume=True continues the supplied clock/state.

    Event and custom times are episode-relative when resume=False and absolute
    simulation times when resume=True.
    """
    t_wall_start = time.perf_counter()
    p_dim = escalation_dim(cfg.architecture)
    if initial_state.P.shape != (p_dim,):
        raise ValueError(
            f"initial_state.P has shape {initial_state.P.shape}; {cfg.architecture.value} requires ({p_dim},); "
            "use convert_state_for_arch() for explicit conversion"
        )
    if cfg.architecture != ArchitectureType.C and (
        initial_state.mode != 0 or initial_state.dwell_on_time != 0.0 or initial_state.dwell_off_time != 0.0
    ):
        raise ValueError("mode and hybrid dwell timers are only valid for ArchitectureType.C")
    if not resume and (initial_state.t != 0.0 or initial_state.sequence != 0):
        raise ValueError("non-zero t/sequence requires resume=True")
    t_start = float(initial_state.t) if resume else 0.0
    if not np.isfinite(duration) or duration < 0.0:
        raise ValueError("duration must be finite and >= 0")
    t_end = t_start + float(duration)
    state = initial_state if resume else EmoState(
        E=initial_state.E, B=initial_state.B, t=0.0, P=initial_state.P,
        mode=initial_state.mode, dwell_on_time=initial_state.dwell_on_time,
        dwell_off_time=initial_state.dwell_off_time,
        baseline_dwell_time=initial_state.baseline_dwell_time,
        epoch=initial_state.epoch, sequence=0,
    )
    event_times = events if not resume else [
        ObservationEvent(
            t_start=max(0.0, ev.t_start - t_start), t_end=max(0.0, ev.t_end - t_start),
            source_type=ev.source_type, evidence_type=ev.evidence_type,
            raw_appraisal=ev.raw_appraisal, quality=ev.quality, confidence=ev.confidence,
            uncertainty=ev.uncertainty, corroborated=ev.corroborated,
            significance=ev.significance, event_id=ev.event_id,
        ) for ev in events
    ]
    seen_ids = set()
    for ev in events:
        if ev.event_id:
            if ev.event_id in seen_ids:
                raise ValueError(f"Duplicate event_id detected: {ev.event_id!r}")
            seen_ids.add(ev.event_id)
    local_custom_times = ([float(t) - t_start for t in custom_times] if (resume and custom_times is not None) else custom_times)
    times = build_time_grid(duration, cfg.dt, event_times, custom_times=local_custom_times)
    accepted_count = 0
    rejected_count = 0
    dropped = [ev for ev in events if ev.t_end <= ev.t_start or ev.t_end <= t_start or ev.t_start >= t_end]
    diag = IntegrationDiagnostics(dropped_events=len(dropped))
    for ev in dropped:
        diag.notes.append(f"Dropped event {ev.event_id or '<anonymous>'}: zero-duration or outside simulation horizon")
    # Existing event intervals are shifted into the local episode clock for resumed runs.

    snapshots: list[AffectSnapshot] = [
        _make_snapshot(
            cfg.subject_id, cfg.architecture, state, np.zeros(6), cfg.boundary_policy, 0, 0,
            cfg.baseline.clamp_min, cfg.baseline.clamp_max,
        )
    ]

    E_list = [state.E.copy()]
    B_list = [state.B.copy()]
    P_list = [state.P.copy()]
    m_list = [state.mode]
    t_list = [state.t]

    for idx in range(len(times) - 1):
        t0, t1 = times[idx], times[idx + 1]
        step_dt = t1 - t0
        if step_dt <= 1e-12:
            continue

        # Aggregate active events covering midpoint of [t0, t1]
        t_mid = 0.5 * (t0 + t1)
        u_step = np.zeros(6, dtype=np.float64)
        u_esc_step = np.zeros(6, dtype=np.float64)
        perm_esc = False
        perm_base_vec = np.zeros(6, dtype=bool)
        for ev in event_times:
            if ev.t_start <= t_mid <= ev.t_end and ev.t_end > ev.t_start:
                dec = evaluate_provenance_gate(ev, policy=cfg.provenance_policy)
                if dec.permitted_for_primary:
                    u_step += dec.effective_impulse
                    accepted_count += 1
                else:
                    rejected_count += 1
                # Escalation permission is interval-local and provenance-gated; it
                # is false as soon as no active corroborated event covers t_mid.
                if dec.permitted_for_escalation:
                    u_esc_step += dec.effective_impulse
                    perm_esc = True
                if dec.permitted_for_baseline:
                    perm_base_vec |= dec.effective_impulse > 0.0

        # Baseline dwell increases while elevated displacement is sustained under trusted input
        disp = np.abs(state.E - state.B)
        new_base_dwell = np.where(
            perm_base_vec & (disp >= cfg.baseline.min_displacement),
            state.baseline_dwell_time + step_dt,
            0.0,
        )

        E_next, B_next, P_next = integrate_step(
            state.E, state.B, state.P, step_dt, u_step,
            cfg.architecture, state.mode, perm_esc, perm_base_vec, new_base_dwell,
            cfg.primary, cfg.baseline, cfg.escalation, cfg.boundary_policy,
            cfg.integration_method, diag, u_escalation=u_esc_step,
        )

        new_mode = state.mode
        new_dwell_on = state.dwell_on_time
        new_dwell_off = state.dwell_off_time
        if cfg.architecture == ArchitectureType.C:
            new_mode, new_dwell_on, new_dwell_off = update_hybrid_mode(
                state.mode, state.dwell_on_time, state.dwell_off_time,
                float(P_next[0]), step_dt, perm_esc, cfg.escalation,
            )

        state = EmoState(
            E=E_next,
            B=B_next,
            t=t_start + t1,
            P=P_next,
            mode=new_mode,
            dwell_on_time=new_dwell_on,
            dwell_off_time=new_dwell_off,
            baseline_dwell_time=new_base_dwell,
            epoch=state.epoch + (1 if new_mode != state.mode else 0),
            sequence=state.sequence + 1,
        )
        snapshots.append(
            _make_snapshot(
                cfg.subject_id, cfg.architecture, state, u_step, cfg.boundary_policy,
                accepted_count, rejected_count, cfg.baseline.clamp_min, cfg.baseline.clamp_max,
            )
        )
        E_list.append(state.E.copy())
        B_list.append(state.B.copy())
        P_list.append(state.P.copy())
        m_list.append(state.mode)
        t_list.append(state.t)

    wall = time.perf_counter() - t_wall_start
    return SimulationResult(
        snapshots=snapshots,
        E_hist=np.vstack(E_list),
        B_hist=np.vstack(B_list),
        P_hist=np.vstack(P_list),
        mode_hist=np.array(m_list, dtype=np.int64),
        t_hist=np.array(t_list, dtype=np.float64),
        diagnostics=diag,
        wall_time_sec=wall,
        final_state=state,
        config=cfg,
        events=tuple(events),
        custom_times=None if custom_times is None else tuple(custom_times),
        reproducibility=get_reproducibility_metadata(),
    )