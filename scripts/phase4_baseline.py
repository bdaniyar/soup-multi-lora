"""Derive training fragmentation and timing from the preserved official outputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from .phase31_official import events


def interval_duration(intervals):
    total = end = 0
    for start, finish in sorted(intervals):
        total += max(0, finish - max(end, start))
        end = max(end, finish)
    return total


def analyze(root):
    drive = json.loads((root / "drive/drive.json").read_text())
    record = events(root / "solution.log")
    by_job = {entry["job_id"]: entry for entry in record if entry["event"] == "job_completed"}
    assignment = {entry["job_id"]: entry for entry in record if entry["event"] == "job_assigned"}
    summary = {}
    for name, scenario in drive["scenarios"].items():
        logs = [by_job[job["id"]] for job in scenario["jobs"].values() if job.get("id") in by_job]
        training = [event["training"] for event in logs]
        shared = sum(log["shared_batches"] for log in training)
        total = sum(log["physical_batches"] for log in training)
        steps = sum(event["steps"] for event in logs)
        ranges = defaultdict(list)
        for event in logs:
            stats = event["training"]
            ranges[event["worker"]].append((stats["started"], stats["finished"]))
        assert shared % 2 == 0  # Baseline permits exactly two active contexts per worker.
        assert len(logs) == scenario["metrics"]["n_done"]
        result = {
            "completed_optimizer_steps": steps,
            "adapter_batch_participations": total,
            "shared_batch_participations": shared,
            "inferred_physical_forward_backward_pairs": total - shared // 2,
            "participations_per_step": total / steps,
            "median_training_window_seconds": median(log["finished"] - log["started"] for log in training),
            "median_assign_to_training_seconds": median(log["training"]["started"] - assignment[log["job_id"]]["at"]
                                                       for log in logs),
            "median_export_seconds": median(log["export_seconds"] for log in training),
            "median_post_seconds": median(job["post_s"] for job in scenario["jobs"].values() if "post_s" in job),
            "nominal_training_window_coverage_by_worker": {str(worker): interval_duration(windows) for worker, windows in ranges.items()},
            "tier_metrics": {},
        }
        for tier in ("fast", "batch"):
            collection = [job for job in scenario["jobs"].values() if job["tier"] == tier and job["finish_s"] is not None]
            result["tier_metrics"][tier] = {
                "median_e2e_seconds": median(job["finish_s"] - job["arrival_s"] for job in collection),
                "median_outside_training_window_seconds": median(
                    job["finish_s"] - job["arrival_s"] - (
                        by_job[job["id"]]["training"]["finished"] - by_job[job["id"]]["training"]["started"]
                    ) for job in collection),
            }
        summary[name] = result
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stand_output", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.stand_output), indent=2))
