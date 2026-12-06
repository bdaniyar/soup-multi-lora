import json
import multiprocessing as mp
import os
import secrets
import tarfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import islice
from math import ceil, isfinite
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
    estimated_cost: float = 0
    typical_length: int = 0
    longest_row: int = 0


def _adaptive_fourth_context_fits(
    residents: list[Task], task: Task, bytes_in_use: int, *, allow_batch: bool, allow_fast: bool,
) -> bool:
    """Keep fourth-context admission narrow and within the measured small-state budget."""
    if bytes_in_use + task.adapter_bytes > 768 * 2**20:
        return False
    contexts = (*residents, task)

    def short_low_rank(context: Task, tier: str) -> bool:
        request = context.work.request
        return (request.tier == tier and request.lora.r <= 16
                and context.longest_row <= 256 and context.typical_length <= 128)

    all_batch = allow_batch and all(short_low_rank(context, "batch") for context in contexts)
    fast_present = any(context.work.request.tier == "fast" for context in contexts)
    safe_fast_mix = allow_fast and fast_present and all(
        context.work.request.tier in {"fast", "batch"}
        and short_low_rank(context, context.work.request.tier)
        for context in contexts
    )
    return all_batch or safe_fast_mix


def training_cost(lengths: list[int], batch: int, epochs: int, rank: int, targets: int, token_budget: int):
    typical = lengths[3 * (len(lengths) - 1) // 4]
    padded = max(sum(lengths), typical * len(lengths))
    # At most one share of the nominal cap per resident adapter in the estimate.
    rows_per_pass = max(1, min(batch, (token_budget // 3) // typical))
    steps = ceil(len(lengths) / batch)
    passes = (len(lengths) // batch) * ceil(batch / rows_per_pass) + ceil((len(lengths) % batch) / rows_per_pass)
    adapter_factor = 1 + rank * targets / (64 * 7)
    return epochs * (padded * (adapter_factor + typical / 1024) + 128 * passes + 192 * steps), typical


class WaitingJobs:
    def __init__(self, fast_burst: int = 3, *, schedule_by_work: bool = False, bounded_lookahead: bool = False):
        self.fast: deque[Task] = deque()
        self.batch: deque[Task] = deque()
        self.fast_burst = fast_burst
        self.fast_streak = 0
        self.schedule_by_work = schedule_by_work
        self.bounded_lookahead = bounded_lookahead
        self.aged_bypasses = 0

    def put(self, task: Task) -> None:
        lane = self.fast if task.work.request.tier == "fast" else self.batch
        lane.append(task)

    def take(
        self, *, idle: bool = True, reserve_fast: bool = False,
        fits: Callable[[Task], bool] | None = None,
        choose: Callable[[Task], tuple] | None = None,
        choose_fast: Callable[[Task], tuple] | None = None,
        choose_batch: Callable[[Task], tuple] | None = None,
    ) -> Task | None:
        use_fast = self.fast and (reserve_fast or not self.batch or self.fast_streak < self.fast_burst)
        lane = self.fast if use_fast else self.batch if not reserve_fast else None
        if not lane:
            return None
        if use_fast and choose_fast is not None:
            choose = choose_fast
        first = lane[0]
        age = perf_counter() - first.enqueued
        can_pass_head = self.bounded_lookahead and not first.exclusive and age < (20 if use_fast else 120)
        sort_by_work = self.schedule_by_work and not use_fast and age < 120
        if self.bounded_lookahead and first.exclusive:
            sort_by_work = False

        def available(task):
            return (idle or not task.exclusive) and (fits is None or fits(task))

        age_guard = 150
        if not use_fast and choose_batch is not None:
            choose, age_guard = choose_batch, 240
        if choose is not None:
            # Aged heads get the next compatible slot after at most two bypasses.
            # A head that cannot fit waits for a slot to drain naturally.
            aged = age >= (20 if use_fast else age_guard)
            guarded = first.exclusive or (aged and (use_fast or self.aged_bypasses >= 2))
            eligible = [task for task in islice(lane, 1 if guarded else 24) if available(task)]
        else:
            if not can_pass_head and not available(first):
                return None
            eligible = [task for task in islice(lane, 12 if can_pass_head or sort_by_work else 1) if available(task)]
        if not eligible:
            return None
        if choose is not None:
            chosen = min(eligible, key=choose)
            if not use_fast:
                self.aged_bypasses = self.aged_bypasses + 1 if chosen is not first and age >= age_guard else 0
        else:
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
    cost_per_second: float | None = None


def _needs_fast_reservation(
    slot: Slot, slots: list[Slot], *, enabled: bool, fast_waiting: bool, per_worker: bool,
) -> bool:
    """Optionally keep a fast slot open on each GPU instead of across the worker pool."""
    scope = (slot,) if per_worker else slots
    return (enabled and fast_waiting and not any(
        active.task.work.request.tier == "fast"
        for candidate in scope for active in candidate.active.values()
    ))


class DualService(RegistryService):
    # One initial generation plus one replacement per slot. One fresh job retry.
    max_generations = 2
    max_attempts = 2
    boot_timeout = 120
    heartbeat_timeout = 60
    # The official harness sends SIGTERM and escalates the whole process group after 5 s.
    # Finish the acknowledged worker shutdown inside that fixed outer deadline.
    shutdown_grace = 3.5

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
        if shared and (shared_options.adaptive_concurrency or shared_options.adaptive_fast_concurrency):
            self.capacity = max(4, self.capacity)
        self.shared_options = shared_options
        self.estimate_work = (shared_options.cost_admission or shared_options.backlog_admission
                              or shared_options.fast_slack_admission)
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
        task = Task(work, tokens=units, adapter_bytes=adapter_bytes)
        if (self.estimate_work or self.shared_options.adaptive_concurrency
                or self.shared_options.adaptive_fast_concurrency):
            lengths = sorted(len(row.input_ids) for row in work.rows)
            train, lora = work.request.train, work.request.lora
            task.estimated_cost, task.typical_length = training_cost(
                lengths, train.batch_size, train.epochs, lora.r, len(lora.targets), self.shared_options.token_budget,
            )
            task.longest_row = lengths[-1]
        self.waiting.put(task)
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
            queue_wait = (payload.started_at - active.task.work.queued_at
                          if active.task.work.queued_at is not None else None)
            event("job_started", job_id=job.job_id, worker=slot.index, generation=slot.generation,
                  assignment=active.command.assignment, queue_wait_seconds=queue_wait)
        if isinstance(payload, Step) and job.status.status == "running":
            if payload.number == job.status.done_steps + 1 <= job.status.total_steps and isfinite(payload.loss):
                self._status(active.task, done_steps=payload.number, loss=payload.loss)
                if self.shared_options.profile_progress:
                    event("step_committed", job_id=job.job_id, worker=slot.index, number=payload.number,
                          assignment=active.command.assignment)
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
        if (self.shared_options.balanced_admission or self.estimate_work
                or self.shared_options.adaptive_concurrency or self.shared_options.adaptive_fast_concurrency) \
                and self.capacity > 1:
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
        residents = [active.task for active in slot.active.values()]

        def fits(task):
            # FP32 weights, gradients and both AdamW moments.
            if len(residents) >= 3 and (
                self.shared_options.adaptive_concurrency or self.shared_options.adaptive_fast_concurrency
            ):
                return _adaptive_fourth_context_fits(
                    residents, task, bytes_in_use,
                    allow_batch=self.shared_options.adaptive_concurrency,
                    allow_fast=self.shared_options.adaptive_fast_concurrency,
                )
            return not slot.active or bytes_in_use + task.adapter_bytes <= 1536 * 2**20

        def key(task):
            seconds = task.estimated_cost / (slot.cost_per_second or 1800)
            if residents:
                match = max(
                    (min(r.typical_length, task.typical_length) / max(r.typical_length, task.typical_length))
                    * (1 if r.work.request.lora.r == task.work.request.lora.r else 0.5)
                    for r in residents
                )
                seconds *= 1.15 - 0.15 * match
            age = now - task.enqueued
            if task.work.request.tier == "fast":
                slack = max(60, 3 * seconds) - age - seconds
                return (slack, task.enqueued)
            # Prefer rescuable work while the bounded aging rule guarantees service to old jobs.
            return (age + seconds > 360, seconds - min(age, 150) * 0.15, task.enqueued)

        def backlog_key(task):
            seconds = task.estimated_cost / (slot.cost_per_second or 1800)
            targets = set(task.work.request.lora.targets)
            compatibility = max((
                (min(resident.typical_length, task.typical_length) / max(resident.typical_length, task.typical_length))
                * (len(targets.intersection(resident.work.request.lora.targets)) /
                   len(targets.union(resident.work.request.lora.targets)))
                * (1 if resident.work.request.lora.r == task.work.request.lora.r else 0.5)
                for resident in residents
            ), default=0.0)
            age = now - task.enqueued
            return (age + seconds > 360, seconds * (1 - 0.15 * compatibility) / (1 + age / 90), task.enqueued)

        with self.lock:
            now = perf_counter()
            reserved_at = 2 if self.shared_options.adaptive_concurrency else self.capacity - 1
            return self.waiting.take(idle=not slot.active, fits=fits,
                                     reserve_fast=reserve and len(slot.active) >= reserved_at,
                                     choose_fast=key if self.shared_options.fast_slack_admission else None,
                                     choose=key if self.shared_options.cost_admission else None,
                                     choose_batch=backlog_key if self.shared_options.backlog_admission else None)

    def _remaining_work(self, slot: Slot) -> float:
        units = 0.0
        for active in slot.active.values():
            state = active.task.work.job.status
            cost = active.task.estimated_cost if self.estimate_work else active.task.tokens
            units += cost * (state.total_steps - state.done_steps) / state.total_steps
        return units / (slot.cost_per_second or 1800) if self.estimate_work else units

    def _dispatch_balanced(self) -> None:
        while True:
            slots = sorted((slot for slot in self.slots if slot.is_ready and len(slot.active) < self.capacity
                            and all(not active.task.exclusive for active in slot.active.values())),
                           key=lambda slot: (self._remaining_work(slot), len(slot.active), slot.index))
            for slot in slots:
                reserve = _needs_fast_reservation(
                    slot, self.slots, enabled=self.shared_options.reserve_fast,
                    fast_waiting=bool(self.waiting.fast), per_worker=self.shared_options.per_worker_fast_reserve,
                )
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
            observed = task.tokens / duration
            prior = self.tokens_per_second
            self.tokens_per_second = observed if prior is None else 0.8 * prior + 0.2 * observed
            if self.estimate_work:
                rate = task.estimated_cost / duration
                prior = slot.cost_per_second
                slot.cost_per_second = rate if prior is None else 0.8 * prior + 0.2 * rate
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
            # CUDA workers ignore SIGTERM (defer_group_termination); SIGKILL follows.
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
