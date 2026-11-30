"""Exercise the real HTTP backend on a separate, synthetic Phase 2 workload."""

import argparse
import http.client
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tarfile
from pathlib import Path
from time import perf_counter, sleep

HOST = "127.0.0.1"
PORT = 8000
MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = ("adapter_config.json", "adapter_model.safetensors")


def request(method, path, body=None, token=None):
    headers = {}
    if body is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(body)
    if token is not None:
        headers["Authorization"] = "Bearer " + token
    client = http.client.HTTPConnection(HOST, PORT, timeout=10)
    started = perf_counter()
    try:
        client.request(method, path, body, headers)
        response = client.getresponse()
        return response.status, response.read(), perf_counter() - started
    finally:
        client.close()


def load_events(log):
    return [
        json.loads(line.split("SOUP_EVENT ", 1)[1])
        for line in log.read_text(errors="replace").splitlines() if "SOUP_EVENT {" in line
    ]


def select(events, name):
    return [item for item in events if item["event"] == name]


def capture_install(log):
    decoder = json.JSONDecoder()
    text = log.read_text(errors="replace")
    for index in range(len(text)):
        if text.startswith('{\n  "runtime_before":', index):
            value, _ = decoder.raw_decode(text[index:])
            return value
    raise RuntimeError("protected installation report is absent")


def profile(label, seed, tier, rank=8, long=False):
    n = 8 if long else 32
    notes = (
        "The field team counted two valves beside a concrete channel and photographed the markings. "
        "The river gauge was steady and the access trail was clear. "
    )
    examples = [
        {
            "instruction": "Summarize the survey note in one sentence.",
            "input": f"Survey record {label}-{i}. " + (notes * 29 if long else notes)
                     + f"The assigned survey marker is station {i + 1}.",
            "output": f"Surveyors inspected the channel and recorded their findings at station {i + 1}.",
        }
        for i in range(n)
    ]
    targets = ["q_proj", "v_proj"]
    if long:
        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    return {
        # A and repeat deliberately reuse the same caller ID.
        "job_id": label, "tier": tier,
        "lora": {"r": rank, "alpha": 2 * rank, "targets": targets},
        "train": {"lr": 0.0002, "epochs": 1, "batch_size": 2 if long else 4,
                  "max_len": 1024 if long else 128, "seed": seed},
        "examples": examples,
    }


def workload():
    orig = profile("alpha", 108, "fast")
    return (
        (("B", profile("bravo", 209, "batch")), ("A", orig)),
        (("C", profile("charlie", 307, "fast", rank=16)),
         ("D", profile("delta", 401, "batch", rank=16))),
        (("r64-long", profile("long", 509, "batch", rank=64, long=True)), ("repeat", orig)),
    )


def unpack(data, target):
    import io

    from soup_lora.archive import validate_archive

    target.mkdir()
    tar_path = target / "original.tar"
    tar_path.write_bytes(data)
    validate_archive(tar_path)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        assert {m.name for m in tar.getmembers()} == set(FILES)
        tar.extractall(target, filter="data")
    tar_path.unlink()


def wait_running(accepted, latencies):
    endpoint = "/v1/jobs/" + accepted["job_id"]
    limit = perf_counter() + 20
    while perf_counter() < limit:
        code, raw, elapsed = request("GET", endpoint, token=accepted["token"])
        assert code == 200
        state = json.loads(raw)["status"]
        if state == "running":
            latencies.append(elapsed)
            return perf_counter()
        if state != "queued":
            raise RuntimeError(f"placement control reached {state} before overlapping submission")
        sleep(0.01)
    raise TimeoutError("placement control never started")


def run_wave(wave, downloads, results, latencies, *, place_repeat=False):
    active = {}
    for name, body in wave:
        code, raw, elapsed = request("POST", "/v1/jobs", body=body)
        assert code == 200, (name, code)
        accepted = json.loads(raw)
        assert accepted["deadline"] > 0 and accepted["tier"] == body["tier"]
        assert accepted["job_id"] not in {job["job_id"] for job in results.values()}
        total = math.ceil(len(body["examples"]) / body["train"]["batch_size"]) * body["train"]["epochs"]
        active[name] = (accepted, total)
        results[name] = {
            "job_id": accepted["job_id"], "tier": body["tier"], "seed": body["train"]["seed"],
            "rank": body["lora"]["r"], "max_len": body["train"]["max_len"],
            "examples": len(body["examples"]), "batch_size": body["train"]["batch_size"],
            "target_modules": body["lora"]["targets"], "learning_rate": body["train"]["lr"],
            "expected_steps": total, "post_seconds": elapsed,
        }
        if place_repeat and len(active) == 1:
            results[name]["observed_running_at"] = wait_running(accepted, latencies)

    names = list(active)
    a, b = (active[name][0] for name in names)
    assert a["token"] != b["token"]
    endpoint = "/v1/jobs/" + a["job_id"]
    for path in (endpoint, endpoint + "/adapter"):
        assert request("GET", path, token=b["token"])[0] == 404
    initial = request("GET", endpoint + "/adapter", token=a["token"])[0]
    assert initial == 409
    limit = perf_counter() + 420
    while active and perf_counter() < limit:
        for name, (accepted, total) in list(active.items()):
            endpoint = "/v1/jobs/" + accepted["job_id"]
            code, raw, elapsed = request("GET", endpoint, token=accepted["token"])
            assert code == 200
            state = json.loads(raw)
            assert state["total_steps"] == total
            if state["status"] == "running":
                latencies.append(elapsed)
            if state["status"] == "failed":
                raise RuntimeError(f"training failed for {name}; see service logs")
            if state["status"] == "done":
                assert state["done_steps"] == total and math.isfinite(state["loss"])
                response, data, download = request("GET", endpoint + "/adapter", token=accepted["token"])
                assert response == 200
                received = perf_counter()
                unpack(data, downloads / name)
                results[name].update(
                    committed_steps=state["done_steps"], final_loss=state["loss"],
                    tar_bytes=len(data), download_seconds=download, received_at=received,
                )
                del active[name]
        if active:
            sleep(0.05)
    if active:
        raise TimeoutError(f"job wave did not finish: {list(active)}")


def wait_ready(process, started):
    blocked = 0
    while perf_counter() - started < 300 and process.poll() is None:
        try:
            code, _, _ = request("GET", "/v1/stats")
            if code == 200:
                return perf_counter(), blocked
            assert code == 503
            blocked += 1
        except OSError:
            pass
        sleep(0.08)
    raise RuntimeError("service did not reach readiness within 300 seconds")


def gpu_memory():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return {uuid.strip(): int(memory) for _, uuid, memory in (row.split(",") for row in output.splitlines())}


def has_pid(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def run_service(mode, output, scratch, snapshot=None):
    env = dict(os.environ)
    env.update({
        "SOUP_KAGGLE_ENV": str(scratch / "env"),
        "SOUP_HF_CACHE": str(scratch / "hub"),
        "HF_XET_CACHE": str(scratch / "xet"),
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "2",
    })
    env.pop("SOUP_KAGGLE_PYTHON", None)
    if snapshot is None:
        env.pop("SOUP_MODEL_PATH", None)
        assert not (scratch / "env").exists() and not (scratch / "hub").exists()
    else:
        env["SOUP_MODEL_PATH"] = str(snapshot)
        env["CUDA_VISIBLE_DEVICES"] = "0"
    argv = ["bash", "run.sh", "--audit", "--artifacts", str(scratch / f"archives-{mode}")]
    if mode == "single":
        argv += ["--device", "cuda:0"]
    log = output / f"{mode}-service.log"
    downloads = scratch / f"downloads-{mode}"
    downloads.mkdir()
    results, latencies = {}, []
    memory_before = gpu_memory()
    with log.open("w") as stream:
        started = perf_counter()
        process = subprocess.Popen(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ready, blocked = wait_ready(process, started)
            print(mode, "ready in", round(ready - started, 3), "seconds", flush=True)
            began = perf_counter()
            for number, wave in enumerate(workload(), start=1):
                run_wave(wave, downloads, results, latencies, place_repeat=(mode == "dual" and number in (1, 3)))
                print(mode, "completed", list(results), flush=True)
            finished = max(item["received_at"] for item in results.values())
        finally:
            stopping = perf_counter()
            process.terminate()
            try:
                process.wait(timeout=22)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            (output / f"{mode}-http.json").write_text(json.dumps(results, indent=2) + "\n")
    service_shutdown_seconds = perf_counter() - stopping
    events = load_events(log)
    completed = {item["job_id"]: item for item in select(events, "job_completed")}
    assert set(completed) == {item["job_id"] for item in results.values()}
    for item in results.values():
        item["worker"] = completed[item["job_id"]]
    intervals = []
    timeline0 = [item["training"] for item in completed.values() if item["worker"] == 0]
    timeline1 = [item["training"] for item in completed.values() if item["worker"] == 1]
    for x in timeline0:
        for y in timeline1:
            begin, end = max(x["started"], y["started"]), min(x["finished"], y["finished"])
            if end > begin:
                intervals.append(end - begin)

    readiness = select(events, "worker_ready")
    shutdown = select(events, "worker_stopped")
    runtime_pids = {process.pid, *(item["pid"] for item in select(events, "worker_spawned"))}
    elapsed = perf_counter() + 8
    while True:
        alive_after = sorted(pid for pid in runtime_pids if has_pid(pid))
        memory_after = gpu_memory()
        released = memory_before.keys() == memory_after.keys() and all(
            memory_after[uuid] <= resident for uuid, resident in memory_before.items()
        )
        if (not alive_after and released) or perf_counter() >= elapsed:
            break
        sleep(0.1)
    checks = {
        "one_model_load_per_job": all(item["model_load_count"] == 1 for item in completed.values()),
        "same_frozen_base_across_jobs": len({item["base_sha256"] for item in completed.values()}) == 1,
        "no_orphan_processes": not alive_after,
        "gpu_memory_released": released,
    }
    if mode == "dual":
        checks.update(
            expected_devices=len(readiness) == 2 and {item["device"] for item in readiness} == {"cuda:0", "cuda:1"},
            independent_workers=len({item["pid"] for item in readiness}) == 2,
            independent_gpus=len({item["gpu_uuid"] for item in readiness}) == 2,
            tesla_t4_workers=bool(readiness) and all("T4" in item["gpu_name"] for item in readiness),
            same_initial_base=len({item["base_sha256"] for item in readiness}) == 1,
            coordinator_cpu_only=select(events, "coordinator_started")[0]["cuda_initialized"] is False,
            readiness_after_both=bool(blocked and readiness and ready >= max(item["at"] for item in readiness)),
            graceful_worker_shutdown=len(shutdown) == 2 and all(
                item["exit_code"] == 0 and item["stop_acknowledged"] for item in shutdown
            ),
            training_overlap=sum(intervals) > 0,
            worker_reuse=all(sum(item["worker"] == i for item in completed.values()) >= 2 for i in (0, 1)),
            duplicate_on_same_worker=(
                results["A"]["worker"]["worker"] == results["repeat"]["worker"]["worker"]
                and results["B"]["worker"]["worker"] == results["r64-long"]["worker"]["worker"]
                and results["A"]["worker"]["worker"] != results["B"]["worker"]["worker"]
                and results["A"]["worker"]["training"]["started"] < results["B"]["worker"]["at"]
                and results["repeat"]["worker"]["training"]["started"] < results["r64-long"]["worker"]["at"]
            ),
        )
    makespan = finished - began
    devices_used = 2 if mode == "dual" else 1
    return {
        "mode": mode, "cold": snapshot is None, "ready_seconds": ready - started, "checks": checks,
        "readiness_503_count": blocked,
        "bootstrap": capture_install(log),
        "model_acquisition": select(events, "model_acquisition"),
        "tokenizer": select(events, "tokenizer_ready"), "workers": readiness,
        "reference": select(events, "reference_ready"), "worker_shutdown": shutdown,
        "shutdown": {"seconds": service_shutdown_seconds, "exit_code": process.returncode,
                     "pids_checked": sorted(runtime_pids), "alive_after": alive_after,
                     "gpu_used_mib_before": memory_before, "gpu_used_mib_after": memory_after},
        "coordinator": select(events, "coordinator_started"), "jobs": results,
        "makespan_seconds": makespan, "jobs_per_wall_hour": len(results) * 3600 / makespan,
        "allocated_device_hours": 2 * makespan / 3600,
        "jobs_per_allocated_device_hour": len(results) * 3600 / (2 * makespan),
        "active_device_hours": devices_used * makespan / 3600,
        "jobs_per_active_device_hour": len(results) * 3600 / (devices_used * makespan),
        "train_overlap_seconds": sum(intervals),
        "status_latency_during_training": {
            "count": len(latencies), "p50_seconds": statistics.median(latencies),
            "p95_seconds": sorted(latencies)[math.ceil(len(latencies) * .95) - 1],
            "max_seconds": max(latencies),
        },
    }


def evaluate(scratch, snapshot):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from soup_lora.data import collate, encode_example
    from soup_lora.schema import Example
    from soup_lora.training import SingleAdapterTrainer

    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    pad = tokenizer.pad_token_id
    heldout = tuple(encode_example(tokenizer, example, 256) for example in (
        Example(instruction="Summarize the weather report.", input="A warm front reached the valley at noon. Light rain settled at dusk.", output="The valley warmed at noon and saw light evening rain."),
        Example(instruction="Summarize the measurement.", input="The tide gate was closed and staff read the downstream gauge at nine.", output="Staff measured the downstream water level while the gate was closed."),
    ))
    tensors = collate(heldout, pad, device)
    base = SingleAdapterTrainer(snapshot, device, pad).base
    checks = {}
    tensors_verified = {}
    for mode in ("dual", "single"):
        checks[mode] = {}
        tensors_verified[mode] = {}
        for wave in workload():
            for name, job in wave:
                path = scratch / f"downloads-{mode}" / name
                config = json.loads((path / FILES[0]).read_text())
                rank, targets = job["lora"]["r"], set(job["lora"]["targets"])
                assert config["base_model_name_or_path"] == MODEL and config["revision"] == REVISION
                assert config["r"] == rank and set(config["target_modules"]) == targets
                expected = {}
                for module_name, module in base.named_modules():
                    if module_name.rsplit(".", 1)[-1] in targets:
                        assert isinstance(module, torch.nn.Linear)
                        prefix = f"base_model.model.{module_name}.lora_"
                        expected[prefix + "A.weight"] = (rank, module.in_features)
                        expected[prefix + "B.weight"] = (module.out_features, rank)
                saved = load_file(path / FILES[1])
                assert expected and {key: tuple(value.shape) for key, value in saved.items()} == expected
                model = PeftModel.from_pretrained(base, path, local_files_only=True).eval()
                reloaded = get_peft_model_state_dict(model, save_embedding_layers=False)
                assert set(reloaded) == set(saved)
                assert all(torch.equal(saved[key], reloaded[key].cpu()) for key in saved)
                tensors_verified[mode][name] = len(saved)
                with torch.inference_mode():
                    loss = float(model(input_ids=tensors[0], attention_mask=tensors[1], labels=tensors[2], use_cache=False).loss)
                assert math.isfinite(loss)
                checks[mode][name] = loss
                base = model.unload()
                del model, saved, reloaded

    def difference(left_mode, left, right_mode, right):
        weights = FILES[1]
        a = load_file(scratch / f"downloads-{left_mode}" / left / weights)
        b = load_file(scratch / f"downloads-{right_mode}" / right / weights)
        assert set(a) == set(b)
        return max(float((a[key] - b[key]).abs().max()) for key in a)

    parity = {}
    for name in checks["dual"]:
        parity[name] = {"parameter_max_abs_error": difference("dual", name, "single", name),
                        "heldout_loss_abs_error": abs(checks["dual"][name] - checks["single"][name])}
    repeated = {
        mode: {
            "parameter_max_abs_error": difference(mode, "A", mode, "repeat"),
            "heldout_loss_abs_error": abs(checks[mode]["A"] - checks[mode]["repeat"]),
        }
        for mode in ("dual", "single")
    }
    return {"heldout_examples": len(heldout), "reloaded_adapters": 12, "loss": checks,
            "verified_adapter_tensors": tensors_verified,
            "matched_layout_dual_vs_single": parity, "same_worker_fresh_repeat": repeated,
            "cuda_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cuda_cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
            "evaluator_torch": str(torch.__version__)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    snapshot = args.scratch / "hub" / "models--Qwen--Qwen3-0.6B" / "snapshots" / REVISION
    if args.evaluate:
        print(json.dumps(evaluate(args.scratch, snapshot)))
        return

    def interrupt(_signum, _frame):
        raise InterruptedError("experiment received SIGTERM")

    signal.signal(signal.SIGTERM, interrupt)

    args.scratch.mkdir(exist_ok=False, parents=True)
    args.output.mkdir(exist_ok=True, parents=True)
    evidence = {"commit": args.commit, "model": MODEL, "revision": REVISION, "status": "failed"}
    started = perf_counter()
    try:
        evidence["hardware"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).splitlines()
        assert len(evidence["hardware"]) == 2 and all("T4" in line for line in evidence["hardware"])
        evidence["dual"] = run_service("dual", args.output, args.scratch)
        assert (snapshot / "model.safetensors").is_file()
        evidence["single"] = run_service("single", args.output, args.scratch, snapshot)
        runner = args.scratch / "env" / "bin/python"
        with (args.output / "peft-reload.log").open("w") as log:
            complete = subprocess.run(
                [str(runner), "-m", "scripts.phase2_experiment", "--evaluate", "--output",
                 str(args.output), "--scratch", str(args.scratch), "--commit", args.commit],
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "0"},
                stdout=subprocess.PIPE, stderr=log, text=True, timeout=300, check=True,
            )
        evidence["peft_reload"] = json.loads(complete.stdout)
        evidence["wall_speedup"] = evidence["single"]["makespan_seconds"] / evidence["dual"]["makespan_seconds"]
        problems = [f"{mode}:{name}" for mode in ("dual", "single")
                    for name, passed in evidence[mode]["checks"].items() if not passed]
        repeats = evidence["peft_reload"]["same_worker_fresh_repeat"]
        problems.extend(
            f"{mode}:same-worker duplicate parity"
            for mode, duplicate in repeats.items() if any(error > 1e-6 for error in duplicate.values())
        )
        if problems:
            raise RuntimeError("checks failed: " + ", ".join(problems))
        evidence["status"] = "passed"
    except Exception as error:
        evidence["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        evidence["wall_seconds"] = perf_counter() - started
        result = args.output / "phase2.json"
        result.write_text(json.dumps(evidence, allow_nan=False, indent=2) + "\n")
        print("Phase 2 evidence:", result, evidence["status"], flush=True)


if __name__ == "__main__":
    main()
