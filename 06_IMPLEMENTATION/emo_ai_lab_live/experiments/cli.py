"""Command-line interface for running scenarios and reproducible experiment suites."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import pathlib
import uuid

from emo_ai.simulation import get_reproducibility_metadata
from experiments.scenarios import run_all_scenarios
from experiments.history_experiments import run_history_divergence_experiment
from experiments.timestep_analysis import run_timestep_analysis
from experiments.sensitivity_analysis import run_sensitivity_and_identifiability
from experiments.architecture_comparison import run_architecture_comparison


LAB_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _save_artifact(name: str, payload: dict) -> pathlib.Path:
    metrics_dir = LAB_ROOT / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_id = uuid.uuid4().hex[:6]
    out_path = metrics_dir / f"{ts}_{short_id}_{name}.json"
    envelope = {
        "experiment_name": name,
        "timestamp_utc": ts,
        "reproducibility": get_reproducibility_metadata(),
        "results": payload,
    }
    out_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Emo-AI Mathematical Experiment Laboratory CLI")
    parser.add_argument(
        "command",
        choices=["scenarios", "history", "timestep", "sensitivity", "compare", "run-all"],
        help="Experiment suite to execute",
    )
    args = parser.parse_args()

    plots_dir = LAB_ROOT / "results" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    if args.command in ("scenarios", "run-all"):
        sc_res = run_all_scenarios()
        p = _save_artifact("scenarios", {"scenarios": sc_res})
        print(f"[scenarios] saved -> {p}")

    if args.command in ("history", "run-all"):
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        plot_p = plots_dir / f"{ts}_subject_a_vs_b.png"
        hist_res = run_history_divergence_experiment(plot_path=plot_p)
        p = _save_artifact("history_experiment", hist_res)
        print(f"[history] saved -> {p} (plot -> {plot_p})")

    if args.command in ("timestep", "run-all"):
        ts_res = run_timestep_analysis()
        p = _save_artifact("timestep_analysis", ts_res)
        print(f"[timestep] saved -> {p}")

    if args.command in ("sensitivity", "run-all"):
        sens_res = run_sensitivity_and_identifiability()
        p = _save_artifact("sensitivity_identifiability", sens_res)
        print(f"[sensitivity] saved -> {p}")

    if args.command in ("compare", "run-all"):
        comp_res = run_architecture_comparison()
        p = _save_artifact("architecture_comparison", comp_res)
        print(f"[compare] saved -> {p}")


if __name__ == "__main__":
    main()