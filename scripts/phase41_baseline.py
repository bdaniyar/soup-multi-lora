"""Aggregate existing official service telemetry outside the service."""

import argparse
import json
from math import prod
from pathlib import Path
from statistics import median

from .phase31_official import SCENARIOS, events
from .phase4_baseline import interval_duration


def analyze(root):
    drive = json.loads((root / "drive/drive.json").read_text())
    records = events(root / "solution.log")
    completed = {event["job_id"]: event for event in records if event["event"] == "job_completed"}
    assigned = {event["job_id"]: event for event in records if event["event"] == "job_assigned"}
    scenarios = {}
    for name, scenario in drive["scenarios"].items():
        jobs = list(scenario["jobs"].values())
        metrics = scenario["metrics"]
        assert len(jobs) == metrics["n_done"]
        result = {}
        for tier in ("fast", "batch"):
            rows = []
            for job in (j for j in jobs if j["tier"] == tier):
                record = completed[job["id"]]
                log = record["training"]
                wall = job["finish_s"] - job["arrival_s"]
                active = log["finished"] - log["started"]
                rows.append({
                    "end_to_end_seconds": wall, "outside_training_window_seconds": wall - active,
                    "training_window_seconds": active, "post_seconds": job["post_s"],
                    "assigned_to_training_seconds": log["started"] - assigned[job["id"]]["at"],
                    "adapter_participations_per_step": log["physical_batches"] / record["steps"],
                })
            result[tier] = {key: median(row[key] for row in rows) for key in rows[0]}
        records_by_worker = {worker: [completed[j["id"]]["training"] for j in jobs
                                     if completed[j["id"]]["worker"] == worker] for worker in (0, 1)}
        result["nominal_worker_training_windows_seconds"] = [
            interval_duration((x["started"], x["finished"]) for x in records_by_worker[worker]) for worker in (0, 1)
        ]
        result["hypothetical_all_on_time_ratio_at_observed_makespan"] = (
            metrics["n_jobs"] * 1800 / metrics["makespan_s"] / scenario["reference_metrics"]["in_sla_per_gpu_hour"]
        )
        scenarios[name] = result
    ceiling = None
    if set(scenarios) == set(SCENARIOS):
        ratios = (row["hypothetical_all_on_time_ratio_at_observed_makespan"] for row in scenarios.values())
        ceiling = prod(ratios) ** (1 / len(SCENARIOS))
    return {"scenarios": scenarios, "hypothetical_all_on_time_score_at_observed_makespans": ceiling}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stand_output", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.stand_output), indent=2))
