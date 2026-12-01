"""Run and observe the unchanged official stand outside the service."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

OUTPUTS = (
    "ready.txt", "solution.log", "drive.log", "isolation.log", "quality.log",
    "drive/drive.json", "drive/quality.json", "iso/isolation.json", "drive/score.json", "score.md",
)
SCENARIOS = ("steady", "burst", "hetero", "tiny")


def official_kit(mount, manifest):
    candidates = []
    for wrapper in mount.rglob("run_stand.sh"):
        if all((wrapper.parent / name).is_file() for name in manifest):
            candidates.append(wrapper.parent)
    if len(candidates) != 1:
        raise RuntimeError(f"Expected exactly one attached official kit, found {len(candidates)}")
    path = candidates[0]
    actual = {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in manifest}
    if actual != manifest:
        raise RuntimeError(f"Official kit checksum mismatch: {[n for n in manifest if manifest[n] != actual[n]]}")
    return path


def read_json(path):
    return json.loads(path.read_text(), parse_constant=lambda token: token) if path.is_file() else {}


def events(path):
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(errors="replace").splitlines():
        if "SOUP_EVENT " in line:
            try:
                records.append(json.loads(line.split("SOUP_EVENT ", 1)[1]))
            except json.JSONDecodeError:
                continue
    return records


def sample_gpu():
    def query(kind, fields):
        try:
            result = subprocess.run(
                ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
                text=True, capture_output=True, timeout=3,
            )
        except subprocess.TimeoutExpired:
            return None
        return result.stdout.strip().splitlines() if result.returncode == 0 else None

    return {
        "devices": query("gpu", "index,uuid,memory.used"),
        "processes": query("compute-apps", "gpu_uuid,pid,used_memory"),
    }


def observe(process, out, evidence):
    log = evidence / "gpu-timeline.jsonl"
    started = monotonic()
    before = sample_gpu()
    phase = None
    with log.open("w", buffering=1) as samples:
        while True:
            finished = process.poll() is not None
            stamp = monotonic()
            active = "boot"
            if (out / "ready.txt").exists():
                active = "drive"
            if (out / "isolation.log").exists():
                active = "isolation"
            if (out / "quality.log").exists():
                active = "quality"
            if (out / "score.md").exists():
                active = "score"
            record = sample_gpu()
            record.update(
                seconds=stamp-started,
                ended_seconds=monotonic()-started,
                phase=active,
            )
            # Observe the wrapper's own five-second sleep and the service's worker PIDs.
            # Inspect only /proc state, never command arguments or service environments.
            children = Path(f"/proc/{process.pid}/task/{process.pid}/children")
            runs = []
            try:
                pids = children.read_text().split()
                for pid in pids:
                    name = Path(f"/proc/{pid}/comm")
                    if name.is_file():
                        runs.append(name.read_text().strip())
            except (FileNotFoundError, ProcessLookupError):
                pass
            record["wrapper_children"] = runs
            samples.write(json.dumps(record) + "\n")
            if active != phase:
                print(f"Official stand phase {active} at {record['seconds']:.1f}s", flush=True)
                phase = active
            if finished:
                break
            sleep(0.35 if active in ("isolation", "quality") and not (out / "drive/quality.json").exists() else 1.6)
    return before


def shutdown_summary(evidence, service, before):
    samples = [json.loads(line) for line in (evidence / "gpu-timeline.jsonl").read_text().splitlines()]
    ready = [event for event in service if event["event"] == "worker_ready"]
    known = {event["pid"] for event in ready}
    quality = next((sample for sample in samples if sample["phase"] in ("quality", "score")), None)
    stop_samples = [
        sample for sample in samples if sample["phase"] == "isolation" and "sleep" in sample["wrapper_children"]
    ]
    released = []
    for sample in stop_samples:
        apps = sample["processes"]
        if apps == [] and sample["devices"] is not None:
            released.append(sample)
    return {
        "ready_workers": ready,
        "stop_events": [event for event in service if event["event"] == "worker_stopped"],
        "baseline_gpu": before,
        "first_observed_shutdown_sleep": stop_samples[0] if stop_samples else None,
        "first_observed_gpu_process_free_during_shutdown": released[0] if released else None,
        "last_shutdown_sample": stop_samples[-1] if stop_samples else None,
        "first_quality_sample": quality,
        "all_service_worker_pids_absent_after_wrapper": bool(known) and
            all(not Path(f"/proc/{pid}").exists() for pid in known),
        "samples": len(samples),
    }


def summarize(out, kit, evidence, code, before, elapsed):
    drive = read_json(out / "drive/drive.json")
    quality = read_json(out / "drive/quality.json")
    isolation = read_json(out / "iso/isolation.json")
    score = read_json(out / "drive/score.json")
    ref = read_json(kit / "reference.json")
    contest = read_json(kit / "contest.json")
    service = events(out / "solution.log")
    by_id = {row["job_id"]: row["training"] for row in service if row["event"] == "job_completed"}
    scenario_results = {}
    windows = contest["windows"]
    for name, scenario in drive.get("scenarios", {}).items():
        tiers = {tier: {"jobs": 0, "on_time": 0, "delivered": 0} for tier in ("fast", "batch")}
        for key, job in scenario["jobs"].items():
            tier = job["tier"]
            values = tiers[tier]
            finish = job["finish_s"]
            values["jobs"] += 1
            if finish is None:
                continue
            values["delivered"] += 1
            window = (max(windows["fast_deadline_min_s"],
                          windows["fast_deadline_x_reference"] * ref["jobs"][key]["t_train_s"])
                      if tier == "fast" else windows["batch_window_s"])
            values["on_time"] += finish <= job["arrival_s"] + window
        training = [by_id[job["id"]] for job in scenario["jobs"].values() if job.get("id") in by_id]
        oom = sum(record["oom_retries"] for record in training)
        scenario_results[name] = {
            "official_metrics": scenario["metrics"],
            "published_reference_jobs_per_gpu_hour": scenario["reference_metrics"]["in_sla_per_gpu_hour"],
            "tiers": tiers,
            "quality": quality.get("by_scenario", {}).get(name),
            "training_reports_joined": len(training),
            "successful_attempt_oom_retries": oom if training else None,
            "successful_attempt_overflow_retries": sum(record["retries"] for record in training)-oom if training else None,
            "peak_allocated_bytes": max((record["peak_allocated_bytes"] for record in training), default=None),
            "peak_reserved_bytes": max((record["peak_reserved_bytes"] for record in training), default=None),
        }
    rounds = {name: {"expected": expected, "delivered": len(round_data.get("finish_s", {})),
                     "errors": len(round_data.get("errors", []))}
              for name, expected in (("round1", 6), ("round2", 5))
              if (round_data := isolation.get("rounds", {}).get(name)) is not None}
    missing = [name for name in OUTPUTS if not (out / name).is_file()]
    return {
        "wrapper_exit_code": code,
        "wrapper_seconds": elapsed,
        "missing_outputs": missing,
        "ready": (out / "ready.txt").read_text().strip() if (out / "ready.txt").is_file() else None,
        "shared_options": next((row for row in service if row["event"] == "shared_options"), None),
        "scenarios": scenario_results,
        "all_expected_scenarios": set(scenario_results) == set(SCENARIOS),
        "api": drive.get("api_checks"),
        "quality_gate": quality.get("pass"),
        "quality_failures": len(quality["failures"]) if "failures" in quality else None,
        "isolation": {key: isolation.get(key) for key in ("pass", "canary", "canary_A", "garbage", "suspect_reuse")},
        "isolation_deliveries": rounds,
        "official_score": score or None,
        "shutdown": shutdown_summary(evidence, service, before),
        "service_requeues": [event["reason"] for event in service if event["event"] == "job_requeued"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists(), "The official output directory must be fresh."
    assert not (args.solution / ".local").exists(), "The service scratch directory must be fresh."
    for executable in ("bash", "curl", "setsid", "nvidia-smi"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Missing shell requirement {executable}")
    with TemporaryDirectory(prefix="soup-official-") as name:
        scratch = Path(name)
        artifacts = scratch / "service-artifacts"
        artifacts.mkdir()
        link = args.solution / ".local"
        link.symlink_to(artifacts, target_is_directory=True)
        env = {name: value for name, value in os.environ.items()
               if not name.startswith("SOUP_") and name not in ("ISO_SEED", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
        env.update(
            PATH=f"{Path(sys.executable).parent}:{env['PATH']}",
            SOUP_HF_CACHE=str(scratch / "service-model"),
            SOUP_KAGGLE_ENV=str(scratch / "service-venv"),
            HF_HOME=str(scratch / "stand-hf"),
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1",
            PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
        )
        started = monotonic()
        try:
            with (args.evidence / "wrapper.log").open("w") as stream:
                with subprocess.Popen(
                    ["bash", str(args.kit / "run_stand.sh"), str(args.solution), str(args.out)],
                    env=env, stdout=stream, stderr=subprocess.STDOUT,
                ) as process:
                    before = observe(process, args.out, args.evidence)
                    code = process.wait()
        finally:
            link.unlink()
        report = summarize(args.out, args.kit, args.evidence, code, before, monotonic()-started)
        (args.evidence / "official-open-summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if code or report["missing_outputs"] or not report["all_expected_scenarios"] or report["official_score"] is None:
        raise SystemExit("Official wrapper failed or left incomplete evidence. Inspect the preserved output.")


if __name__ == "__main__":
    main()
