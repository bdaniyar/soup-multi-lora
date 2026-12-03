"""Compare balanced and cost-based admission on paired synthetic HTTP arrivals."""

import argparse
from pathlib import Path
from statistics import median

from soup_lora.schema import ALL_TARGETS, ATTENTION_TARGETS

from .phase3_experiment import http_mode, payload, write


def workload():
    profiles = (
        (0, "batch", 16, ALL_TARGETS, 4, 28, False),
        (0, "batch", 32, ALL_TARGETS, 3, 18, False),
        (0, "batch", 8, ATTENTION_TARGETS, 4, 20, False),
        (0, "batch", 16, ALL_TARGETS, 4, 28, False),
        (0, "batch", 16, ALL_TARGETS, 3, 12, True),
        (0, "batch", 4, ATTENTION_TARGETS, 3, 16, False),
        (0, "batch", 16, ALL_TARGETS, 2, 20, False),
        (0, "batch", 8, ATTENTION_TARGETS, 4, 24, False),
        (0.5, "fast", 16, ALL_TARGETS, 1, 12, False),
        (1.5, "fast", 4, ATTENTION_TARGETS, 2, 18, False),
        (2, "fast", 32, ALL_TARGETS, 4, 16, False),
        (2.5, "fast", 8, ATTENTION_TARGETS, 4, 12, True),
    )
    bodies, arrivals = {}, {}
    for i, (arrival, tier, rank, targets, batch, count, long) in enumerate(profiles):
        name = f"{tier}-{i}"
        bodies[name] = payload(name, 181 + i, rank, sorted(targets), batch=batch, count=count, tier=tier, long=long)
        arrivals[name] = arrival
    return bodies, arrivals


def summarize(result, bodies):
    trial, = result["trials"]
    jobs = trial["jobs"]
    assert not any(job["worker"]["training"]["retries"] for job in jobs.values())
    training = [job["worker"]["training"] for job in jobs.values()]
    metrics = {key: trial[key] for key in (
        "makespan_seconds", "useful_tokens_per_second", "padded_tokens", "physical_batches",
        "shared_batches", "optimizer_steps", "status_seconds", "auth",
    )}
    metrics["peak_allocated_bytes"] = max(item["peak_allocated_bytes"] for item in training)
    metrics["peak_reserved_bytes"] = max(item["peak_reserved_bytes"] for item in training)
    metrics["delivered"] = len(jobs)
    metrics["worker_exits"] = [item["exit_code"] for item in result["shutdown"]]
    metrics["memory_released"] = all(
        result["memory_after"][device] <= used for device, used in result["memory_before"].items()
    )
    for tier in ("fast", "batch"):
        selected = {name: job for name, job in jobs.items() if bodies[name]["tier"] == tier}
        delays = [job["received_at"] - job["submitted_at"] for job in selected.values()]
        queues = [job["worker"]["training"]["started"] - job["submitted_at"] for job in selected.values()]
        metrics[tier] = {"median_latency_seconds": median(delays), "max_latency_seconds": max(delays),
                         "median_queue_seconds": median(queues), "max_queue_seconds": max(queues)}
    return metrics


def run(snapshot, output, scratch):
    bodies, arrivals = workload()
    report = {"arrivals_seconds": arrivals, "runs": []}
    for index, variant in enumerate(("control", "cost", "cost", "control")):
        flags = ("--cost-admission",) if variant == "cost" else ()
        run_output, run_scratch = output / f"{index}-{variant}", scratch / str(index)
        run_output.mkdir()
        run_scratch.mkdir()
        result = http_mode(snapshot, run_scratch, run_output, "shared", 1, bodies, flags=flags, arrivals=arrivals)
        write(run_output / "result.json", result)
        report["runs"].append({"variant": variant, **summarize(result, bodies)})
        write(output / "admission.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True)
    run(args.snapshot, args.output, args.scratch)
