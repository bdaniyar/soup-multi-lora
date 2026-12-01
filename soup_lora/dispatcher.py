import json
import multiprocessing as mp
import os
import secrets
import tarfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import islice
from math import isfinite
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, sleep, time

from .archive import validate_archive
from .service import RegistryService, Work
from .telemetry import event
from .worker import (
    Assign, BootFailed, Completed, Failed, Heartbeat, Ready, SharedBatch, Started, Step, Stop, Stopping,
    SharedOptions, WorkerConfig, WorkerEvent, cuda_worker,
)


@dataclass
class Task:
    work: Work
    attempts: int = 0
    exclusive: bool = False
    enqueued: float = field(default_factory=perf_counter)
    tokens: int = 0
    adapter_bytes: int = 0


class WaitingJobs:
    def __init__(self, fast_burst: int = 3, *, schedule_by_work: bool = False, bounded_lookahead: bool = False):
        self.fast: deque[Task] = deque()
        self.batch: deque[Task] = deque()
        self.fast_burst = fast_burst
        self.fast_streak = 0
        self.schedule_by_work = schedule_by_work
        self.bounded_lookahead = bounded_lookahead

    def put(self, task: Task) -> None:
        lane = self.fast if task.work.request.tier == "fast" else self.batch
        lane.append(task)

    def take(
        self, *, idle: bool = True, reserve_fast: bool = False,
        fits: Callable[[Task], bool] | None = None,
    ) -> Task | None:
        use_fast = self.fast and (reserve_fast or not self.batch or self.fast_streak < self.fast_burst)
        lane = self.fast if use_fast else self.batch if not reserve_fast else None
        if not lane:
            return None
        first = lane[0]
        age = perf_counter() - first.enqueued
        can_pass_head = self.bounded_lookahead and not first.exclusive and age < (20 if use_fast else 120)
        sort_by_work = self.schedule_by_work and not use_fast and age < 120
        if self.bounded_lookahead and first.exclusive:
            sort_by_work = False

        def available(task):
            return (idle or not task.exclusive) and (fits is None or fits(task))

        if not can_pass_head and not available(first):
            return None
        eligible = [task for task in islice(lane, 12 if can_pass_head or sort_by_work else 1) if available(task)]
        if not eligible:
            return None
        chosen = min(eligible, key=lambda task: task.tokens) if sort_by_work else eligible[0]
        if use_fast:
            self.fast_streak = min(self.fast_streak + 1, self.fast_burst)
        else:
            self.fast_streak = 0
        if chosen is first:
            return lane.popleft()
        lane.remove(chosen)
        return chosen


@dataclass(frozen=True)
class Active:
    task: Task
    command: Assign


@dataclass
class Slot:
    index: int
    visible: str
    generation: int = 0
    process: BaseProcess | None = None
    pipe: Connection | None = None
    spawned_at: float = 0
    last_seen: float = 0
    is_ready: bool = False
    active: dict[str, Active] = field(default_factory=dict)
    stop_acknowledged: bool = False


class DualService(RegistryService):
    # One initial generation plus one replacement per slot. One fresh job retry.
    max_generations = 2
    max_attempts = 2
    boot_timeout = 120
    heartbeat_timeout = 60
    shutdown_grace = 15

    def __init__(
        self, prepare, artifacts: Path, model_path: Path, pad_id: int,
        visible: tuple[str, str], *, audit: bool = False, shared: bool = False,
        shared_options: SharedOptions = SharedOptions(), worker_target=cuda_worker,
    ):
        super().__init__(prepare, artifacts)
        self.model_path = model_path
        self.pad_id = pad_id
        self.audit = audit
        self.capacity = shared_options.capacity if shared else 1
        self.shared_options = shared_options
        self.adapter_bytes_per_rank = {}
        if self.capacity > 2:
            config = json.loads((model_path / "config.json").read_text())
            hidden, intermediate = config["hidden_size"], config["intermediate_size"]
            q = config["num_attention_heads"] * config["head_dim"]
            kv = config["num_key_value_heads"] * config["head_dim"]
            self.adapter_bytes_per_rank = {
                name: config["num_hidden_layers"] * width * 16
                for name, width in {
                    "q_proj": hidden + q, "k_proj": hidden + kv, "v_proj": hidden + kv,
                    "o_proj": q + hidden, "gate_proj": hidden + intermediate,
                    "up_proj": hidden + intermediate, "down_proj": hidden + intermediate,
                }.items()
            }
        self.worker_target = worker_target
        self.context = mp.get_context("spawn")
        self.slots = [Slot(index, device) for index, device in enumerate(visible)]
        self.waiting = WaitingJobs(schedule_by_work=shared_options.schedule_by_work,
                                   bounded_lookahead=shared_options.balanced_admission)
        self.enabled = Event()
        self.closing = Event()
        self.wake = Event()
        self.tokens_per_second: float | None = None
        self.supervisor = Thread(target=self._supervise, name="gpu-dispatcher")

    def enqueue(self, work: Work) -> None:
        adapter_bytes = work.request.lora.r * sum(
            self.adapter_bytes_per_rank.get(target, 0) for target in work.request.lora.targets
        )
        units = sum(len(row.input_ids) for row in work.rows) * work.request.train.epochs
        self.waiting.put(Task(work, tokens=units, adapter_bytes=adapter_bytes))
        self.wake.set()

    def fast_window(self, request, rows) -> float:
        rate = self.tokens_per_second
        estimated = sum(len(row.input_ids) for row in rows) * request.train.epochs / rate if rate else 0
        return max(60, 3 * estimated)

    def ready(self) -> bool:
        return self.enabled.is_set()

    def start(self) -> None:
        self.supervisor.start()

    def stop(self) -> None:
        self.closing.set()
        self.wake.set()
        self.supervisor.join()

    def _spawn(self, slot: Slot) -> None:
        slot.generation += 1
        slot.stop_acknowledged = False
        config = WorkerConfig(
            slot.index, slot.generation, slot.visible, self.model_path, self.pad_id, self.audit, self.capacity,
            self.shared_options,
        )
        parent, child = self.context.Pipe()
        process = self.context.Process(
            target=self.worker_target, args=(config, child), name=f"soup-gpu-{slot.index}",
        )
        slot.spawned_at = slot.last_seen = perf_counter()
        try:
            process.start()
        except Exception as exc:
            parent.close()
            event("worker_spawn_failed", index=slot.index, generation=slot.generation, error=type(exc).__name__)
        else:
            slot.process, slot.pipe = process, parent
            event("worker_spawned", index=slot.index, generation=slot.generation, pid=process.pid, visible=slot.visible)
        finally:
            child.close()

    def _supervise(self) -> None:
        try:
            while not self.closing.is_set():
                for slot in self.slots:
                    if slot.process is None and slot.generation < self.max_generations:
                        self._spawn(slot)
                    if slot.process is not None:
                        reason = self._check_slot(slot)
                        if reason:
                            self._retire(slot, reason)
                if all(slot.is_ready for slot in self.slots):
                    if not self.enabled.is_set():
                        self.enabled.set()
                        event("service_ready")
                else:
                    self.enabled.clear()
                self._dispatch()
                self.wake.wait(0.02)
                self.wake.clear()
        finally:
            self.enabled.clear()
            self._shutdown()

    def _check_slot(self, slot: Slot) -> str | None:
        reason = self._receive(slot)
        if reason:
            return reason
        if not slot.process.is_alive():
            return f"exit:{slot.process.exitcode}"
        elapsed = perf_counter() - slot.last_seen
        if elapsed > (self.heartbeat_timeout if slot.is_ready else self.boot_timeout):
            return "heartbeat timeout" if slot.is_ready else "initialization timeout"
        return None

    def _receive(self, slot: Slot) -> str | None:
        try:
            for _ in range(64):
                if not slot.pipe.poll():
                    break
                message = slot.pipe.recv()
                if isinstance(message, WorkerEvent) and message.generation == slot.generation:
                    slot.last_seen = perf_counter()
                    reason = self._handle(slot, message.payload)
                    if reason:
                        return reason
        except (EOFError, OSError):
            return "worker pipe closed"
        return None

    def _handle(self, slot: Slot, payload) -> str | None:
        if isinstance(payload, Ready) and not slot.is_ready:
            if payload.pid != slot.process.pid:
                return "unexpected worker PID"
            slot.is_ready = True
            event(
                "worker_ready", index=slot.index, generation=slot.generation, pid=payload.pid,
                device=f"cuda:{slot.index}", visible=slot.visible, gpu_name=payload.gpu_name,
                gpu_uuid=payload.gpu_uuid, base_sha256=payload.base_sha256,
                spawn_seconds=payload.entered - slot.spawned_at, load_seconds=payload.load_seconds,
                model_loaded_at=payload.loaded,
            )
        if isinstance(payload, BootFailed):
            return f"initialization:{payload.error}"
        if isinstance(payload, Heartbeat):
            return None
        if isinstance(payload, SharedBatch):
            event("shared_batch", worker=slot.index, generation=slot.generation,
                  pid=slot.process.pid, **payload.metrics)
            return None
        if isinstance(payload, Stopping) and self.closing.is_set():
            slot.stop_acknowledged = True
            return None
        active = slot.active.get(getattr(payload, "assignment", None))
        if active is None:
            return None
        job = active.task.work.job
        if isinstance(payload, Started) and job.status.status == "queued":
            self._status(active.task, status="running")
            event("job_started", job_id=job.job_id, worker=slot.index, generation=slot.generation,
                  assignment=active.command.assignment)
        if isinstance(payload, Step) and job.status.status == "running":
            if payload.number == job.status.done_steps + 1 <= job.status.total_steps and isfinite(payload.loss):
                self._status(active.task, done_steps=payload.number, loss=payload.loss)
        if isinstance(payload, Completed):
            self._complete(slot, active, payload)
        if isinstance(payload, Failed):
            slot.active.pop(active.command.assignment)
            self._recover(active, payload.error)
        return None

    def _status(self, task: Task, **changes) -> None:
        job = task.work.job
        with self.lock:
            job.status = job.status.model_copy(update=changes)

    def _dispatch(self) -> None:
        if all(slot.process is None and slot.generation >= self.max_generations for slot in self.slots):
            self._fail_waiting("no GPU worker available")
        if self.shared_options.balanced_admission and self.capacity > 1:
            self._dispatch_balanced()
            return
        for slot in self.slots:
            if not slot.is_ready or any(active.task.exclusive for active in slot.active.values()):
                continue
            while len(slot.active) < self.capacity:
                reserve = (self.shared_options.reserve_fast and self.capacity > 1 and slot.index == 0
                           and all(active.task.work.request.tier == "batch" for active in slot.active.values()))
                task = self._take_for_slot(slot, reserve=reserve)
                if task is None:
                    break
                self._assign(slot, task)
                if task.exclusive:
                    break

    def _take_for_slot(self, slot: Slot, *, reserve: bool) -> Task | None:
        bytes_in_use = sum(active.task.adapter_bytes for active in slot.active.values())

        def fits(task):
            # FP32 weights, gradients and both AdamW moments.
            return not slot.active or bytes_in_use + task.adapter_bytes <= 1536 * 2**20

        with self.lock:
            return self.waiting.take(idle=not slot.active, fits=fits,
                                     reserve_fast=reserve and len(slot.active) == self.capacity - 1)

    @staticmethod
    def _remaining_work(slot: Slot) -> float:
        units = 0.0
        for active in slot.active.values():
            state = active.task.work.job.status
            units += active.task.tokens * (state.total_steps - state.done_steps) / state.total_steps
        return units

    def _dispatch_balanced(self) -> None:
        while True:
            slots = sorted((slot for slot in self.slots if slot.is_ready and len(slot.active) < self.capacity
                            and all(not active.task.exclusive for active in slot.active.values())),
                           key=lambda slot: (self._remaining_work(slot), len(slot.active), slot.index))
            fast_active = any(active.task.work.request.tier == "fast"
                              for slot in self.slots for active in slot.active.values())
            for slot in slots:
                reserve = self.shared_options.reserve_fast and not fast_active and bool(self.waiting.fast)
                task = self._take_for_slot(slot, reserve=reserve)
                if task is not None:
                    self._assign(slot, task)
                    break
            else:
                return

    def _assign(self, slot: Slot, task: Task) -> None:
        work = task.work
        task.attempts += 1
        assignment = secrets.token_hex(8)
        directory = work.job.archive.parent
        command = Assign(assignment, directory / ".inputs.json", directory / f".{assignment}.tar", work.request.tier)
        active = Active(task, command)
        try:
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            command.payload.write_text(json.dumps({
                "training": {"train": work.request.train.model_dump(), "lora": work.request.lora.model_dump()},
                "rows": [(row.input_ids, row.labels) for row in work.rows],
            }, separators=(",", ":")))
            slot.pipe.send(command)
        except OSError as exc:
            self._recover(active, type(exc).__name__)
            return
        slot.active[assignment] = active
        event(
            "job_assigned", job_id=work.job.job_id, worker=slot.index, generation=slot.generation,
            pid=slot.process.pid, attempt=task.attempts, tier=work.request.tier, assignment=assignment,
        )

    def _complete(self, slot: Slot, active: Active, completed: Completed) -> None:
        task = active.task
        job = task.work.job
        slot.active.pop(active.command.assignment)
        try:
            if job.status.status != "running" or completed.steps != job.status.done_steps or completed.steps != job.status.total_steps:
                raise ValueError("missing committed steps")
            validate_archive(active.command.candidate)
            os.replace(active.command.candidate, job.archive)
        except (OSError, tarfile.TarError, ValueError, TypeError, KeyError, AttributeError) as exc:
            self._recover(active, f"delivery:{type(exc).__name__}")
            return
        self._status(task, status="done", done_at=time())
        self._unlink(active.command.payload)
        duration = completed.training.get("total_step_seconds", 0)
        if duration > 0:
            units = sum(len(row.input_ids) for row in task.work.rows) * task.work.request.train.epochs
            observed = units / duration
            prior = self.tokens_per_second
            self.tokens_per_second = observed if prior is None else 0.8 * prior + 0.2 * observed
        event(
            "job_completed", job_id=job.job_id, worker=slot.index, generation=slot.generation,
            pid=slot.process.pid, steps=completed.steps, model_load_count=completed.model_load_count,
            base_sha256=completed.base_sha256, training=completed.training, assignment=active.command.assignment,
        )

    @staticmethod
    def _unlink(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            event("cleanup_failed", error=type(exc).__name__)

    def _recover(self, active: Active, reason: str) -> None:
        task = active.task
        self._unlink(active.command.candidate)
        self._unlink(active.command.payload)
        if task.attempts < self.max_attempts and not self.closing.is_set():
            # All state from the failed attempt is discarded before replay.
            if "OOM" in reason or "OutOfMemory" in reason:
                task.exclusive = True
            self._status(task, status="queued", done_steps=0, loss=None)
            with self.lock:
                self.waiting.put(task)
            event("job_requeued", job_id=task.work.job.job_id, attempt=task.attempts, reason=reason)
        else:
            self._fail(task, reason)

    def _fail(self, task: Task, reason: str) -> None:
        self._status(task, status="failed")
        event("job_failed", job_id=task.work.job.job_id, reason=reason)

    def _fail_waiting(self, reason: str) -> None:
        with self.lock:
            pending = list(self.waiting.fast) + list(self.waiting.batch)
            self.waiting.fast.clear()
            self.waiting.batch.clear()
        for task in pending:
            self._fail(task, reason)

    def _retire(self, slot: Slot, reason: str) -> None:
        process = slot.process
        slot.is_ready = False
        if process.is_alive():
            process.terminate()
            process.join(0.25)
            if process.is_alive():
                process.kill()
        process.join()
        event(
            "worker_stopped", index=slot.index, generation=slot.generation, pid=process.pid,
            reason=reason, exit_code=process.exitcode, stop_acknowledged=slot.stop_acknowledged,
        )
        process.close()
        slot.pipe.close()
        slot.process = slot.pipe = None
        for active in slot.active.values():
            self._recover(active, reason)
        slot.active.clear()

    def _shutdown(self) -> None:
        live = [slot for slot in self.slots if slot.process is not None]
        for slot in live:
            try:
                slot.pipe.send(Stop())
            except OSError:
                pass
        deadline = perf_counter() + self.shutdown_grace
        while perf_counter() < deadline and any(slot.process.is_alive() for slot in live):
            for slot in live:
                self._receive(slot)
            sleep(0.02)
        for slot in live:
            self._receive(slot)
            self._retire(slot, "shutdown")
        self._fail_waiting("shutdown")
