"""Emo-AI Mathematical Experiment Laboratory core package."""

from .state import (
    COORD_NAMES,
    AXIS_NAMES,
    AXIS_PAIRS,
    ArchitectureType,
    EmoState,
    AffectSnapshot,
)
from .coordinates import (
    BoundaryPolicy,
    RelativeExcursion,
    compute_relative_excursion,
    compute_axis_conflict,
    compute_non_destructive_net_summary,
)
from .provenance import (
    SourceType,
    EvidenceType,
    ProvenancePolicy,
    ObservationEvent,
    evaluate_provenance_gate,
)
from .baselines import (
    BaselinePolicy,
    BaselineConfig,
    compute_baseline_derivative,
)
from .primary_dynamics import (
    PrimaryConfig,
    primary_derivative,
    exact_primary_step,
)

__all__ = [
    "COORD_NAMES",
    "AXIS_NAMES",
    "AXIS_PAIRS",
    "ArchitectureType",
    "EmoState",
    "AffectSnapshot",
    "BoundaryPolicy",
    "RelativeExcursion",
    "compute_relative_excursion",
    "compute_axis_conflict",
    "compute_non_destructive_net_summary",
    "SourceType",
    "EvidenceType",
    "ProvenancePolicy",
    "ObservationEvent",
    "evaluate_provenance_gate",
    "BaselinePolicy",
    "BaselineConfig",
    "compute_baseline_derivative",
    "PrimaryConfig",
    "primary_derivative",
    "exact_primary_step",
]