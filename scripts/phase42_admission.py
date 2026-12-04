"""Compare balanced and cost-based admission on paired synthetic HTTP arrivals."""

import argparse
from math import ceil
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


def backlog_workload():
    profiles = (
        (32, 4, 3, 8, ATTENTION_TARGETS, 128),
        (60, 6, 7, 16, ALL_TARGETS, 256),
        (96, 6, 9, 32, ALL_TARGETS, 256),
        (68, 4, 4, 16, ALL_TARGETS, 160),
        (56, 5, 8, 8, ATTENTION_TARGETS, 256),
        (76, 8, 3, 16, ALL_TARGETS, 128),
    )
    arrivals = []
    for index in range(36):
        count, batch, repeats, rank, targets, limit = profiles[index % len(profiles)]
        name = f"backlog-{index}"
        body = payload(name, 801 + index, rank, sorted(targets), batch=batch, count=count)
        body["train"]["max_len"] = limit
        for row, example in enumerate(body["examples"]):
            example["input"] += " The survey noted a channel and two trees." * (repeats + row % 4)
        arrivals.append((index // 12 * 0.7, name, body))
    for index in range(6):
        name = f"fast-{index}"
        body = payload(name, 1541 + index, 8, sorted(ATTENTION_TARGETS), batch=2, count=32, tier="fast")
        arrivals.append((0.4 + index * 0.8, name, body))
    arrivals.sort(key=lambda item: item[0])
    return {name: body for _, name, body in arrivals}, {name: start for start, name, _ in arrivals}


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


def run(snapshot, output, scratch, *, backlog=False):
    bodies, arrivals = backlog_workload() if backlog else workload()
    report = {"arrivals_seconds": arrivals, "runs": []}
    variants = ("control", "backlog") if backlog else ("control", "cost", "cost", "control")
    for index, variant in enumerate(variants):
        flags = ("--no-backlog-admission",) if variant == "control" else (f"--{variant}-admission",)
        run_output, run_scratch = output / f"{index}-{variant}", scratch / str(index)
        run_output.mkdir()
        run_scratch.mkdir()
        result = http_mode(snapshot, run_scratch, run_output, "shared", 1, bodies, flags=flags, arrivals=arrivals)
        write(run_output / "result.json", result)
        metrics = summarize(result, bodies)
        if backlog:
            report["synthetic_latency_targets_seconds"] = {"fast": 60, "batch": 360}
            jobs = result["trials"][0]["jobs"]
            for tier, limit in report["synthetic_latency_targets_seconds"].items():
                selected = [job for name, job in jobs.items() if bodies[name]["tier"] == tier]
                latencies = sorted(job["received_at"] - job["submitted_at"] for job in selected)
                waits = [job["worker"]["training"]["started"] - job["submitted_at"] for job in selected]
                metrics[tier].update(p95_latency_seconds=latencies[ceil(0.95 * len(latencies)) - 1],
                                     on_time=sum(latency <= limit for latency in latencies), count=len(selected),
                                     admitted_after_120_seconds=sum(wait > 120 for wait in waits),
                                     admitted_after_240_seconds=sum(wait > 240 for wait in waits))
        report["runs"].append({"variant": variant, **metrics})
        write(output / "admission.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--backlog-trial", action="store_true")
    args = parser.parse_args()
    args.scratch.mkdir(parents=True)
    run(args.snapshot, args.output, args.scratch, backlog=args.backlog_trial)
