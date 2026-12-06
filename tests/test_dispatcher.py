import hashlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter, sleep
from urllib.request import urlopen

import pytest
import torch
from fastapi.testclient import TestClient

from soup_lora.archive import ADAPTER_FILES, publish_archive
from soup_lora.data import EncodedExample
from soup_lora.dispatcher import (
    DualService, Task, WaitingJobs, _adaptive_fourth_context_fits, _needs_fast_reservation, training_cost,
)
from soup_lora.schema import JobRequest, JobStatus
from soup_lora.service import Job, Work, create_service_app
from soup_lora.worker import (
    Assign, BootFailed, Completed, Ready, SharedOptions, Started, Step, Stop, Stopping, WorkerConfig, WorkerEvent,
    cuda_worker,
)


def fake_worker(config, pipe):
    control = config.model_path

    def send(payload, generation=config.generation):
        pipe.send(WorkerEvent(generation, payload))

    if config.index == 0 and config.generation == 1 and (control / "boot_failure").exists():
        send(BootFailed("InjectedInitializationFailure"))
        return

    entered = perf_counter()
    while (control / "hold_ready").exists() and not (control / f"ready_{config.index}").exists():
        sleep(0.01)
    send(Ready(os.getpid(), entered, perf_counter(), 0.01, "CPU fixture", config.visible, "frozen"))
    while isinstance(command := pipe.recv(), Assign):
        body = json.loads(command.payload.read_text())
        train = body["training"]["train"]
        rows = body["rows"]
        total = ((len(rows) + train["batch_size"] - 1) // train["batch_size"]) * train["epochs"]
        send(Started(command.assignment))
        # Explicit negative controls for stale generations, IDs and out-of-order step messages.
        send(Step(command.assignment, 1, 999.0), config.generation - 1)
        send(Step("obsolete-assignment", 1, 999.0))
        send(Step(command.assignment, 2, 999.0))

        started = perf_counter()
        for step in range(1, total + 1):
            sleep(0.025)
            send(Step(command.assignment, step, 0.125))
            send(Step(command.assignment, step, 999.0))
            if train["seed"] == 101 and not (control / "crashed").exists():
                (control / "crashed").touch()
                os._exit(47)
        while (control / "hold_delivery").exists() and not (control / "release").exists():
            sleep(0.01)
        if train["seed"] == 202:
            command.candidate.write_bytes(b"invalid tar")
        else:
            with open(command.candidate.parent / "adapter_config.json", "w") as output:
                json.dump({"peft_type": "LORA", "r": body["training"]["lora"]["r"]}, output)
            values = hashlib.sha256(json.dumps([train["seed"], rows]).encode()).digest()
            header = json.dumps({"fixture": {"dtype": "U8", "shape": [len(values)], "data_offsets": [0, len(values)]}}).encode()
            weights = command.candidate.parent / "adapter_model.safetensors"
            weights.write_bytes(len(header).to_bytes(8, "little") + header + values)
            publish_archive(command.candidate.parent, command.candidate)
            weights.unlink()
            (command.candidate.parent / "adapter_config.json").unlink()
        finished = perf_counter()
        send(Completed(
            command.assignment, total,
            {"started": started, "finished": finished, "total_step_seconds": finished - started},
            1, "frozen",
        ))
    if isinstance(command, Stop):
        send(Stopping())
        if (control / "slow_exit").exists():
            sleep(3.1)


def crash_group_worker(config, pipe):
    if config.index != 0 or config.generation != 1:
        fake_worker(config, pipe)
        return
    now = perf_counter()
    pipe.send(WorkerEvent(config.generation, Ready(os.getpid(), now, now, 0, "CPU fixture", config.visible, "frozen")))
    commands = [pipe.recv() for _ in range(config.capacity)]
    for command in commands:
        pipe.send(WorkerEvent(config.generation, Started(command.assignment)))
        pipe.send(WorkerEvent(config.generation, Step(command.assignment, 1, 0.5)))
    while not (config.model_path / "release_group").exists():
        sleep(0.01)
    os._exit(47)


def prepare(job):
    return tuple(
        EncodedExample((1, 2), (-100, 2 + sum(ord(c) for c in row.output) % 100)) for row in job.examples
    )


def events(caplog, kind):
    records = [json.loads(r.message.removeprefix("SOUP_EVENT ")) for r in caplog.records if r.message.startswith("SOUP_EVENT ")]
    return [record for record in records if record["event"] == kind]


def until(check, seconds=8):
    stop = perf_counter() + seconds
    while perf_counter() < stop:
        result = check()
        if result:
            return result
        sleep(0.02)
    raise AssertionError("condition not reached before timeout")


def post(client, payload, *, seed=None):
    if seed is not None:
        payload = {**payload, "train": {**payload["train"], "seed": seed}}
    result = client.post("/v1/jobs", json=payload)
    assert result.status_code == 200, result.text
    return result.json()


def auth(job):
    return {"Authorization": "Bearer " + job["token"]}


def status(client, job):
    return client.get("/v1/jobs/" + job["job_id"], headers=auth(job)).json()


def adapter(client, job, bearer=None):
    return client.get("/v1/jobs/" + job["job_id"] + "/adapter", headers=auth(job if bearer is None else bearer))


def adapter_contents(response):
    assert response.status_code == 200
    with tarfile.open(fileobj=BytesIO(response.content), mode="r:") as archive:
        assert tuple(archive.getnames()) == ADAPTER_FILES
        return archive.extractfile(ADAPTER_FILES[1]).read()


def test_spawned_workers_readiness_parallel_delivery_and_isolation(tmp_path, payload, caplog):
    caplog.set_level(logging.INFO, logger="soup_lora.events")
    (tmp_path / "hold_ready").touch()
    (tmp_path / "ready_0").touch()
    (tmp_path / "hold_delivery").touch()
    service = DualService(prepare, tmp_path / "artifacts", tmp_path, 0, ("0", "1"), worker_target=fake_worker)
    with TestClient(create_service_app(service)) as client:
        try:
            until(lambda: len(events(caplog, "worker_ready")) == 1)
            assert client.get("/v1/stats").status_code == 503
            (tmp_path / "ready_1").touch()
            until(lambda: client.get("/v1/stats").status_code == 200)
            assert service.context.get_start_method() == "spawn"
            workers = events(caplog, "worker_ready")
            assert {w["visible"] for w in workers} == {"0", "1"}
            assert len({record["pid"] for record in workers} | {os.getpid()}) == 3

            first = post(client, payload)
            second = post(client, payload, seed=8)
            assert first["job_id"] != second["job_id"] and first["token"] != second["token"]
            until(lambda: all(status(client, job).get("done_steps") == 4 for job in (first, second)))
            assert status(client, first)["status"] == status(client, second)["status"] == "running"
            assert status(client, first)["loss"] == status(client, second)["loss"] == 0.125
            assert adapter(client, first).status_code == 409
            assert adapter(client, second, first).status_code == 404
            wrong = client.get("/v1/jobs/" + first["job_id"], headers=auth(second))
            assert wrong.status_code == 404 and wrong.json() == {"detail": "job not found"}
            assert not (tmp_path / "artifacts" / first["job_id"] / "adapter.tar").exists()
        finally:
            (tmp_path / "release").touch()

        until(lambda: all(status(client, job)["status"] == "done" for job in (first, second)))
        repeat = post(client, payload)
        until(lambda: status(client, repeat)["status"] == "done")
        assert adapter_contents(adapter(client, first)) == adapter_contents(adapter(client, repeat))
        assert adapter_contents(adapter(client, first)) != adapter_contents(adapter(client, second))
        completed = until(lambda: events(caplog, "job_completed") if len(events(caplog, "job_completed")) == 3 else None)
        a, b = (next(event for event in completed if event["job_id"] == x["job_id"]) for x in (first, second))
        assert {a["worker"], b["worker"]} == {0, 1}
        assert max(a["training"]["started"], b["training"]["started"]) < min(a["training"]["finished"], b["training"]["finished"])
        assert all(event["steps"] == 4 and event["model_load_count"] == 1 for event in completed)
        starts = events(caplog, "job_started")
        assert len(starts) == 3
        assert all(isinstance(row["queue_wait_seconds"], (int, float))
                   and row["queue_wait_seconds"] >= 0 for row in starts)

    assert not service.supervisor.is_alive()
    stopped = events(caplog, "worker_stopped")
    assert len(stopped) == 2
    assert all(record["exit_code"] == 0 and record["stop_acknowledged"] for record in stopped)
    assert all(slot.process is None for slot in service.slots)


def test_worker_death_replays_and_invalid_delivery_fails(tmp_path, payload, caplog):
    caplog.set_level(logging.INFO, logger="soup_lora.events")
    service = DualService(prepare, tmp_path / "artifacts", tmp_path, 0, ("0", "1"), worker_target=fake_worker)
    with TestClient(create_service_app(service)) as client:
        until(lambda: client.get("/v1/stats").status_code == 200)
        interrupted = post(client, payload, seed=101)
        until(lambda: status(client, interrupted)["status"] == "done")
        assert status(client, interrupted)["done_steps"] == 4
        assert (tmp_path / "crashed").exists()
        assert any(e["job_id"] == interrupted["job_id"] for e in events(caplog, "job_requeued"))
        until(lambda: client.get("/v1/stats").status_code == 200)
        assert any(e["generation"] == 2 for e in events(caplog, "worker_ready"))

        invalid = post(client, payload, seed=202)
        until(lambda: status(client, invalid)["status"] == "failed")
        assert adapter(client, invalid).status_code == 409
        tries = [e["attempt"] for e in events(caplog, "job_assigned") if e["job_id"] == invalid["job_id"]]
        assert tries == [1, 2]
        assert not (tmp_path / "artifacts" / invalid["job_id"] / "adapter.tar").exists()
        valid = post(client, payload)
        until(lambda: status(client, valid)["status"] == "done")


def test_initialization_failure_gets_one_replacement(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="soup_lora.events")
    (tmp_path / "boot_failure").touch()
    service = DualService(prepare, tmp_path, tmp_path, 0, ("0", "1"), worker_target=fake_worker)
    with TestClient(create_service_app(service)) as client:
        until(lambda: client.get("/v1/stats").status_code == 200)
        assert any(e["reason"] == "initialization:InjectedInitializationFailure" for e in events(caplog, "worker_stopped"))
        assert any(e["index"] == 0 and e["generation"] == 2 for e in events(caplog, "worker_ready"))


def test_worker_death_recovers_both_active_assignments(tmp_path, payload, caplog):
    caplog.set_level(logging.INFO, logger="soup_lora.events")
    service = DualService(
        prepare, tmp_path / "artifacts", tmp_path, 0, ("0", "1"),
        shared=True, worker_target=crash_group_worker,
    )
    with TestClient(create_service_app(service)) as client:
        until(lambda: client.get("/v1/stats").status_code == 200)
        first, second = post(client, payload), post(client, payload, seed=8)
        try:
            until(lambda: all(status(client, job)["done_steps"] == 1 for job in (first, second)))
            assert adapter(client, first, second).status_code == 404
            assert adapter(client, first).status_code == 409
        finally:
            (tmp_path / "release_group").touch()
        until(lambda: all(status(client, job)["status"] == "done" for job in (first, second)))
        assert all(status(client, job)["done_steps"] == 4 for job in (first, second))
        assert adapter_contents(adapter(client, first)) != adapter_contents(adapter(client, second))
    ids = {first["job_id"], second["job_id"]}
    assert {record["job_id"] for record in events(caplog, "job_requeued")} == ids
    initial = [record for record in events(caplog, "job_assigned") if record["attempt"] == 1]
    assert {record["worker"] for record in initial} == {0}
    assert len({record["assignment"] for record in initial}) == 2
    assert all(slot.process is None for slot in service.slots)


def test_slow_acknowledged_shutdown_exits_without_signals(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="soup_lora.events")
    (tmp_path / "slow_exit").touch()
    service = DualService(prepare, tmp_path, tmp_path, 0, ("0", "1"), worker_target=fake_worker)
    started = perf_counter()
    with TestClient(create_service_app(service)) as client:
        until(lambda: client.get("/v1/stats").status_code == 200)
    assert service.shutdown_grace < 5.0
    assert perf_counter() - started < 5.0
    stopped = events(caplog, "worker_stopped")
    assert len(stopped) == 2
    assert all(item["stop_acknowledged"] and item["exit_code"] == 0 for item in stopped)


def stop_like_official_wrapper(tmp_path, *, defer):
    """Start the fixture service with setsid and stop it like run_stand.sh does."""
    if defer:
        (tmp_path / "defer_sigterm").touch()
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])}
    log = tmp_path / "service.log"
    with log.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("group_shutdown_service.py")), str(tmp_path), str(port)],
            stdout=output, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
    try:
        def ready():
            try:
                with urlopen(f"http://127.0.0.1:{port}/v1/stats", timeout=1) as response:
                    return response.status == 200
            except OSError:
                return False

        until(ready, seconds=60)
        signalled = perf_counter()
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        exited = perf_counter() - signalled
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
    stopped = [json.loads(line.split("SOUP_EVENT ", 1)[1]) for line in log.read_text().splitlines()
               if "SOUP_EVENT " in line]
    # Uvicorn re-raises SIGTERM after its graceful shutdown, so the coordinator's own
    # return code is -15 either way; the wrapper does not inspect it.
    return [row for row in stopped if row["event"] == "worker_stopped"], exited


def test_group_sigterm_keeps_acknowledged_worker_shutdown(tmp_path):
    stopped, exited = stop_like_official_wrapper(tmp_path, defer=True)
    assert exited < 5.0
    assert [(row["index"], row["generation"]) for row in sorted(stopped, key=lambda r: r["index"])] == [(0, 1), (1, 1)]
    assert all(row["stop_acknowledged"] and row["exit_code"] == 0 for row in stopped)


def test_group_sigterm_without_deferral_kills_workers_before_stop(tmp_path):
    # Negative control matching official v11: the original workers exited -15 without
    # acknowledgment. The coordinator may replace them before its own shutdown starts.
    stopped, _ = stop_like_official_wrapper(tmp_path, defer=False)
    originals = [row for row in stopped if row["generation"] == 1]
    assert len(originals) == 2
    assert {row["exit_code"] for row in originals} == {-signal.SIGTERM}
    assert not any(row["stop_acknowledged"] for row in originals)


def test_cuda_worker_ignores_sigterm_before_loading(monkeypatch):
    if torch.cuda.is_available():
        pytest.skip("checks the CPU-only boot failure path")
    sent = []

    class Pipe:
        def send(self, message):
            sent.append(message)

        def close(self):
            pass

    for name in ("CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    previous = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        cuda_worker(WorkerConfig(0, 1, "0", Path("."), 0, False, 1, SharedOptions()), Pipe())
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert isinstance(sent[0].payload, BootFailed)


def test_fast_priority_bounded_with_fifo_per_tier(payload):
    jobs = WaitingJobs()
    for i, tier in enumerate(["batch", "fast", "fast", "fast", "fast", "batch"]):
        job = Job(str(i), b"token", Path("staged"),
                  JobStatus(status="queued", done_steps=0, total_steps=4, loss=None, done_at=None))
        request = JobRequest.model_validate({**payload, "tier": tier})
        jobs.put(Task(Work(job, request, ())))
    assert [jobs.take().work.job.job_id for _ in range(6)] == ["1", "2", "3", "0", "4", "5"]
    assert jobs.take() is None


def test_fast_slack_admission_reorders_only_young_fast_jobs_and_preserves_old_head(payload, monkeypatch):
    now = 300.0
    monkeypatch.setattr("soup_lora.dispatcher.perf_counter", lambda: now)
    jobs = WaitingJobs()
    state = JobStatus(status="queued", done_steps=0, total_steps=4, loss=None, done_at=None)

    def add(name, tier, cost, age):
        request = JobRequest.model_validate({**payload, "job_id": name, "tier": tier})
        work = Work(Job(name, b"token", Path("staged"), state), request, ())
        jobs.put(Task(work, enqueued=now - age, estimated_cost=cost))

    add("large-fast", "fast", 100, 0)
    add("urgent-fast", "fast", 10, 0)
    add("batch", "batch", 1, 0)
    choose_fast = lambda task: (task.estimated_cost,)
    assert jobs.take(choose_fast=choose_fast).work.job.job_id == "urgent-fast"
    assert jobs.take(choose_fast=choose_fast).work.job.job_id == "large-fast"
    assert jobs.take(choose_fast=choose_fast).work.job.job_id == "batch"

    guarded = WaitingJobs()
    add_old = lambda name, cost: guarded.put(Task(
        Work(Job(name, b"token", Path("staged"), state),
             JobRequest.model_validate({**payload, "job_id": name, "tier": "fast"}), ()),
        enqueued=now - 21, estimated_cost=cost,
    ))
    add_old("aged-head", 100)
    add_old("lower-slack", 1)
    assert guarded.take(choose_fast=choose_fast).work.job.job_id == "aged-head"


def test_short_work_preference_ages_and_reserves_a_fast_slot(payload):
    from time import perf_counter

    jobs = WaitingJobs(schedule_by_work=True)
    now = perf_counter()
    for name, tier, work, age in (("old", "batch", 500, 130), ("long", "batch", 300, 0),
                                   ("short", "batch", 80, 0), ("fast", "fast", 450, 0)):
        request = JobRequest.model_validate({**payload, "tier": tier})
        state = JobStatus(status="queued", done_steps=0, total_steps=4, loss=None, done_at=None)
        jobs.put(Task(Work(Job(name, b"token", Path("staged"), state), request, ()),
                      enqueued=now - age, tokens=work))
    assert jobs.take(reserve_fast=True).work.job.job_id == "fast"
    assert jobs.take(reserve_fast=True) is None
    assert jobs.take().work.job.job_id == "old"
    assert jobs.take().work.job.job_id == "short"
    assert jobs.take(fits=lambda task: task.tokens < 300) is None
    assert jobs.take().work.job.job_id == "long"


def test_admission_looks_past_a_young_nonfitting_head_and_then_ages(payload):
    jobs = WaitingJobs(schedule_by_work=True, bounded_lookahead=True)
    state = JobStatus(status="queued", done_steps=0, total_steps=4, loss=None, done_at=None)
    request = JobRequest.model_validate({**payload, "tier": "batch"})
    for name, size in (("head", 800), ("small", 100), ("medium", 200)):
        jobs.put(Task(Work(Job(name, b"token", Path("staged"), state), request, ()),
                      tokens=size, adapter_bytes=size))
    fits = lambda task: task.adapter_bytes < 500
    assert jobs.take(idle=False, fits=fits).work.job.job_id == "small"
    jobs.batch[0].enqueued -= 121
    assert jobs.take(idle=False, fits=fits) is None
    assert jobs.take().work.job.job_id == "head"
    assert jobs.take(idle=False, fits=fits).work.job.job_id == "medium"


def test_cost_admission_bounds_overtaking_after_the_head_ages(payload):
    jobs = WaitingJobs(bounded_lookahead=True)
    request = JobRequest.model_validate({**payload, "tier": "batch"})
    state = JobStatus(status="queued", done_steps=0, total_steps=4, loss=None, done_at=None)
    for name, cost in (("head", 1000), ("first", 20), ("second", 30), ("third", 40)):
        work = Work(Job(name, b"token", Path("staged"), state), request, ())
        jobs.put(Task(work, enqueued=perf_counter() - 160, estimated_cost=cost))
    choose = lambda task: (task.estimated_cost,)
    assert [jobs.take(choose=choose).work.job.job_id for _ in range(4)] == ["first", "second", "head", "third"]


def test_backlog_admission_keeps_fast_fifo_and_bounds_old_batch_bypasses(payload, monkeypatch):
    now = 300.0
    monkeypatch.setattr("soup_lora.dispatcher.perf_counter", lambda: now)
    jobs = WaitingJobs(schedule_by_work=True, bounded_lookahead=True)
    state = JobStatus(status="queued", done_steps=0, total_steps=4, loss=None, done_at=None)
    for name, tier, age, cost in (
        ("head", "batch", 130, 1000), ("first", "batch", 60, 20),
        ("second", "batch", 0, 30), ("third", "batch", 0, 40), ("fourth", "batch", 0, 50),
        ("fast-first", "fast", 10, 100), ("fast-second", "fast", 5, 10),
    ):
        request = JobRequest.model_validate({**payload, "tier": tier})
        work = Work(Job(name, b"token", Path("staged"), state), request, ())
        jobs.put(Task(work, enqueued=now - age, estimated_cost=cost))

    def choose(task):
        return (task.estimated_cost,)

    assert [jobs.take(choose_batch=choose).work.job.job_id for _ in range(3)] == ["fast-first", "fast-second", "first"]
    now += 115
    assert [jobs.take(choose_batch=choose).work.job.job_id for _ in range(4)] == ["second", "third", "head", "fourth"]


def test_cost_estimate_includes_optimizer_steps_activation_width_and_adapter_shape():
    lengths = [96] * 32
    control = training_cost(lengths, 8, 1, 8, 2, 2048)
    assert training_cost(lengths, 2, 1, 8, 2, 2048)[0] > control[0]
    assert training_cost([192] * 32, 8, 1, 8, 2, 2048)[0] > control[0]
    assert training_cost(lengths, 8, 1, 32, 7, 2048)[0] > control[0]
    assert training_cost(lengths, 8, 2, 8, 2, 2048) == (2 * control[0], control[1])


def test_adaptive_fourth_fast_context_is_opt_in_shape_and_memory_guarded(payload):
    def task(name, tier="fast", rank=8, longest=128, typical=96, size=64 * 2**20):
        request = JobRequest.model_validate({
            **payload, "job_id": name, "tier": tier,
            "lora": {**payload["lora"], "r": rank, "alpha": 2 * rank},
        })
        state = JobStatus(status="queued", done_steps=0, total_steps=4, loss=None, done_at=None)
        work = Work(Job(name, b"token", Path("staged"), state), request, ())
        return Task(work, adapter_bytes=size, typical_length=typical, longest_row=longest)

    residents = [task(f"fast-{i}") for i in range(3)]
    candidate = task("fast-3")
    bytes_in_use = sum(item.adapter_bytes for item in residents)
    assert not _adaptive_fourth_context_fits(residents, candidate, bytes_in_use,
                                             allow_batch=False, allow_fast=False)
    assert _adaptive_fourth_context_fits(residents, candidate, bytes_in_use,
                                         allow_batch=False, allow_fast=True)

    mixed = [task("one-fast"), task("one-batch", tier="batch"), task("another-batch", tier="batch")]
    assert _adaptive_fourth_context_fits(mixed, candidate, bytes_in_use,
                                         allow_batch=False, allow_fast=True)
    for invalid in (task("wide", rank=32), task("batch-wide", tier="batch", rank=32),
                    task("long", longest=257), task("typical-long", typical=129)):
        assert not _adaptive_fourth_context_fits([*residents[:2], invalid], candidate,
                                                 bytes_in_use, allow_batch=False, allow_fast=True)
    assert not _adaptive_fourth_context_fits(residents, task("oversize", size=64 * 2**20),
                                             768 * 2**20, allow_batch=False, allow_fast=True)


def test_adaptive_fourth_batch_guard_is_unchanged(payload):
    def task(name):
        request = JobRequest.model_validate({**payload, "job_id": name, "tier": "batch"})
        state = JobStatus(status="queued", done_steps=0, total_steps=4, loss=None, done_at=None)
        return Task(Work(Job(name, b"token", Path("staged"), state), request, ()),
                    adapter_bytes=32 * 2**20, typical_length=96, longest_row=128)

    residents = [task(f"batch-{i}") for i in range(3)]
    candidate = task("batch-3")
    bytes_in_use = sum(item.adapter_bytes for item in residents)
    assert _adaptive_fourth_context_fits(residents, candidate, bytes_in_use,
                                         allow_batch=True, allow_fast=False)
    assert not _adaptive_fourth_context_fits(residents, candidate, bytes_in_use,
                                             allow_batch=False, allow_fast=True)


def test_adaptive_fast_concurrency_expands_shared_worker_capacity_only_when_enabled(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
        "head_dim": 4, "num_key_value_heads": 1, "num_hidden_layers": 2,
    }))

    def service(options):
        return DualService(prepare, tmp_path / "artifacts", model, 0, ("0", "1"),
                           shared=True, shared_options=options, worker_target=fake_worker)

    control = service(SharedOptions(capacity=3))
    candidate = service(SharedOptions(capacity=3, adaptive_fast_concurrency=True))
    assert control.capacity == 3
    assert candidate.capacity == 4


def test_fast_reservation_is_per_worker_even_after_another_worker_gets_fast():
    def active(tier):
        return SimpleNamespace(task=SimpleNamespace(
            work=SimpleNamespace(request=SimpleNamespace(tier=tier)),
        ))

    worker_with_fast = SimpleNamespace(active={"fast": active("fast"), "batch": active("batch")})
    worker_without_fast = SimpleNamespace(active={"batch": active("batch"), "another-batch": active("batch")})
    slots = [worker_with_fast, worker_without_fast]
    assert not _needs_fast_reservation(worker_with_fast, slots, enabled=True, fast_waiting=True,
                                       per_worker=False)
    assert not _needs_fast_reservation(worker_without_fast, slots, enabled=True, fast_waiting=True,
                                       per_worker=False)
    assert not _needs_fast_reservation(worker_with_fast, slots, enabled=True, fast_waiting=True,
                                       per_worker=True)
    assert _needs_fast_reservation(worker_without_fast, slots, enabled=True, fast_waiting=True,
                                   per_worker=True)
    assert not _needs_fast_reservation(worker_without_fast, slots, enabled=True, fast_waiting=False,
                                       per_worker=True)
    assert not _needs_fast_reservation(worker_without_fast, slots, enabled=False, fast_waiting=True,
                                       per_worker=True)


def test_adaptive_fast_concurrency_dispatches_four_mixed_jobs_per_worker(tmp_path, payload, caplog):
    caplog.set_level(logging.INFO, logger="soup_lora.events")
    (tmp_path / "hold_ready").touch()
    (tmp_path / "hold_delivery").touch()
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
        "head_dim": 4, "num_key_value_heads": 1, "num_hidden_layers": 2,
    }))
    options = SharedOptions(capacity=3, adaptive_concurrency=True, adaptive_fast_concurrency=True,
                            per_worker_fast_reserve=True, reserve_fast=True)
    service = DualService(prepare, tmp_path / "artifacts", model, 0, ("0", "1"), shared=True,
                          shared_options=options, worker_target=fake_worker)
    with TestClient(create_service_app(service)) as client:
        jobs = []
        try:
            jobs = [post(client, {**payload, "tier": "fast" if i % 2 else "batch"}, seed=500 + i)
                    for i in range(8)]
            (tmp_path / "ready_0").touch()
            (tmp_path / "ready_1").touch()
            until(lambda: client.get("/v1/stats").status_code == 200)
            until(lambda: len(events(caplog, "job_assigned")) == 8)
            assigned = events(caplog, "job_assigned")
            assert {slot: sum(row["worker"] == slot for row in assigned) for slot in (0, 1)} == {0: 4, 1: 4}
            assert all({row["tier"] for row in assigned if row["worker"] == slot} == {"fast", "batch"}
                       for slot in (0, 1))
            assert all(status(client, job)["status"] in {"queued", "running"} for job in jobs)
        finally:
            (tmp_path / "release").touch()

        until(lambda: all(status(client, job)["status"] == "done" for job in jobs))
    def stopped_workers():
        rows = events(caplog, "worker_stopped")
        return rows if len(rows) == 2 else None

    stopped = until(stopped_workers)
    assert all(row["exit_code"] == 0 and row["stop_acknowledged"] for row in stopped)
