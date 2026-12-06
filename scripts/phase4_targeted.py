"""Run the official drive's public scenario subset and evaluate the resulting adapters."""

import argparse
import json
import os
import signal
import subprocess
import sys
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

from runner import events, sample_gpu
from phase4_shutdown import shutdown_result
import psutil


def timing_summary(values):
    if not values:
        return {"count": 0, "p50_s": None, "p95_s": None, "max_s": None, "sum_s": 0.0}
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    lower, upper = int(position), ceil(position)
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return {
        "count": len(ordered), "p50_s": median(ordered),
        "p95_s": p95,
        "max_s": ordered[-1], "sum_s": sum(ordered),
    }


def request_timing_summary(selected, api_posts, preparations, starts):
    client_posts, handlers, preparations_s, queue_waits, acceptance_delays = [], [], [], [], []
    for job in selected:
        job_id = job.get("id")
        if job_id not in api_posts:
            continue
        client_posts.append(job["post_s"])
        handlers.append(api_posts[job_id]["seconds"])
        preparations_s.append(preparations[job_id]["seconds"])
        acceptance_delays.append(job["submit_t"] + job["post_s"] - job["arrival_s"])
        if job_id in starts and starts[job_id].get("queue_wait_seconds") is not None:
            queue_waits.append(starts[job_id]["queue_wait_seconds"])
    return {
        "client_post": timing_summary(client_posts),
        "service_handler": timing_summary(handlers),
        "self_prepare": timing_summary(preparations_s),
        "queue_to_worker_start": timing_summary(queue_waits),
        "arrival_to_post_ack": timing_summary(acceptance_delays),
    }


def wait_ready(proc):
    end = monotonic() + 300
    while proc.poll() is None and monotonic() < end:
        try:
            with urlopen("http://127.0.0.1:8000/v1/stats", timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, URLError):
            sleep(0.3)
    raise RuntimeError("Service did not become ready within 300 seconds")


def run_logged(command, log, env):
    with log.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)


def run(kit, solution, out, evidence, flags, scenarios, model_cache=None):
    reference = kit / "reference.json"
    paths = out / "drive"
    paths.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="soup-targeted-") as name:
        scratch = Path(name)
        env = {name: val for name, val in os.environ.items() if not name.startswith("SOUP_")}
        offline = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        for key in offline:
            env.pop(key, None)
        cache = Path(model_cache) if model_cache is not None else scratch / "service-model"
        cache.mkdir(parents=True, exist_ok=True)
        env.update(SOUP_KAGGLE_ENV=str(scratch / "venv"), SOUP_HF_CACHE=str(cache),
                   HF_HOME=str(scratch / "stand-model"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        before = sample_gpu()
        started = monotonic()
        service_log = out / "solution.log"
        with service_log.open("w") as stream:
            task = subprocess.Popen(["bash", "run.sh", "--artifacts", str(scratch / "archives"), *flags],
                                    cwd=solution, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            try:
                wait_ready(task)
                ready = monotonic() - started
                (out / "ready.txt").write_text(f"ready after {ready:.3f} s\n")
                run_logged([sys.executable, kit / "stand_drive.py", "--reference", reference,
                            "--out", paths, "--scenarios", scenarios], out / "drive.log", env)
            finally:
                task.terminate()
                try:
                    task.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(task.pid, signal.SIGKILL)
                    task.wait()
        after = sample_gpu()
        (evidence / "targeted-shutdown.json").write_text(json.dumps({"before": before, "after": after}, indent=2))
        run_logged([sys.executable, kit / "stand_quality.py", "--drive", paths, "--reference", reference],
                   out / "quality.log", env)

    drive = json.loads((paths / "drive.json").read_text())
    quality = json.loads((paths / "quality.json").read_text())
    record = events(service_log)
    stopped = [event for event in record if event["event"] == "worker_stopped"]
    shutdown = shutdown_result(stopped, after, psutil.pid_exists)
    completion = {event["job_id"]: event["training"] for event in record if event["event"] == "job_completed"}
    api_posts = {event["job_id"]: event for event in record
                 if event["event"] == "api_post_timing" and event.get("status_code") == 200}
    preparations = {event["job_id"]: event for event in record if event["event"] == "prepare_complete"}
    starts = {}
    for row in record:
        if row["event"] == "job_started":
            starts.setdefault(row["job_id"], row)
    ref = json.loads(reference.read_text())
    config = json.loads((kit / "contest.json").read_text())
    data = {}
    for scenario, selection in drive["scenarios"].items():
        data[scenario] = {"metrics": selection["metrics"], "quality": quality["by_scenario"][scenario]}
        timing = data[scenario]["tiers"] = {}
        selected_all = list(selection["jobs"].values())
        post_timing = data[scenario]["post_timing"] = {
            "all": request_timing_summary(selected_all, api_posts, preparations, starts),
        }
        for tier in ("fast", "batch"):
            times, training, delays = [], [], []
            on_time = 0
            selected = {key: job for key, job in selection["jobs"].items() if job["tier"] == tier}
            for key, job in selected.items():
                if job["finish_s"] is None:
                    continue
                latency = job["finish_s"] - job["arrival_s"]
                times.append(latency)
                limit = (config["windows"]["batch_window_s"] if tier == "batch" else
                         max(config["windows"]["fast_deadline_min_s"],
                             config["windows"]["fast_deadline_x_reference"] * ref["jobs"][key]["t_train_s"]))
                on_time += latency <= limit
                tr = completion[job["id"]]
                training.append(tr["finished"]-tr["started"])
                delays.append(latency-training[-1])
            timing[tier] = {
                "total": len(selected), "delivered": len(times), "on_time": on_time,
                "end_to_end": timing_summary(times),
                "training_window": timing_summary(training),
                "outside_training_window": timing_summary(delays),
            }
            post_timing[tier] = request_timing_summary(
                list(selected.values()), api_posts, preparations, starts,
            )
        training = [completion[job["id"]] for job in selection["jobs"].values() if job.get("id") in completion]
        data[scenario].update(
            physical_batch_participations=sum(tr["physical_batches"] for tr in training),
            mixed_batch_participations=sum(tr["shared_batches"] for tr in training),
            oom_retries=sum(tr["oom_retries"] for tr in training),
            overflow_retries=sum(tr["retries"]-tr["oom_retries"] for tr in training),
            peak_allocated_bytes=max((tr["peak_allocated_bytes"] for tr in training), default=None),
            peak_reserved_bytes=max((tr["peak_reserved_bytes"] for tr in training), default=None),
        )
    summary = {
        "kind": "official scenario subset; no official aggregate score",
        "options": flags, "ready_seconds": ready, "scenarios": data, "api": drive["api_checks"],
        "service_timing_event_counts": {
            "successful_posts": len(api_posts), "completed_preparations": len(preparations),
            "worker_start_acks": len(starts),
            "rejected_preparations": sum(event["event"] == "prepare_rejected" for event in record),
        },
        "model_acquisition": [event for event in record if event["event"] == "model_acquisition"],
        "preparation_configuration": [event for event in record if event["event"] == "tokenizer_ready"],
        "workers_stopped": stopped, "shutdown": shutdown,
        "wall_seconds": monotonic()-started,
    }
    (evidence / "targeted.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if (set(data) != set(scenarios.split(",")) or not drive["api_checks"]["pass"]
            or not all(r["quality"]["pass"] and r["metrics"]["n_done"] == r["metrics"]["n_jobs"]
                       for r in data.values())):
        raise RuntimeError("Targeted API, quality or delivery check failed")
    if not shutdown["pass"]:
        raise RuntimeError("Targeted graceful shutdown check failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--kit", type=Path, required=True)
    cli.add_argument("--solution", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--evidence", type=Path, required=True)
    cli.add_argument("--flags", required=True)
    cli.add_argument("--scenarios", default="burst,tiny")
    cli.add_argument("--model-cache", type=Path,
                     help="reuse a pinned local model snapshot across paired runs")
    args = cli.parse_args()
    run(args.kit, args.solution, args.out, args.evidence, json.loads(args.flags), args.scenarios,
        args.model_cache)
