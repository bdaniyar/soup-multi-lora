import json
import os
import signal
import traceback
from dataclasses import asdict, dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter


@dataclass(frozen=True)
class SharedOptions:
    capacity: int = 2
    supervised_head: bool = False
    token_budget: int = 1024
    actual_lengths: bool = False
    length_aware: bool = False
    fused_adamw: bool = False
    reserve_fast: bool = False
    profile_batches: bool = False
    schedule_by_work: bool = False
    causal_sdpa: bool = False
    limit_padding: bool = False
    balanced_admission: bool = False
    cost_admission: bool = False
    backlog_admission: bool = False
    adaptive_concurrency: bool = False
    adaptive_fast_concurrency: bool = False
    per_worker_fast_reserve: bool = False
    fast_slack_admission: bool = False
    prioritize_steps: bool = False
    grouped_lora: bool = False
    contiguous_lora: bool = False
    selective_contiguous: bool = False
    lora_compute: str = "fp32"
    fused_residual: bool = False
    join_residuals: bool = False
    shape_lookahead: bool = False
    fast_width_guard: bool = False
    fast_rows_first: bool = False
    grouped_autograd: bool = False
    split_routing: bool = False
    foreach_unscale: bool = False
    profile_progress: bool = False


@dataclass(frozen=True)
class WorkerConfig:
    index: int
    generation: int
    visible: str
    model_path: Path
    pad_id: int
    audit: bool
    capacity: int = 1
    shared_options: SharedOptions = SharedOptions()


@dataclass(frozen=True)
class Assign:
    assignment: str
    payload: Path
    candidate: Path
    tier: str = "batch"


@dataclass(frozen=True)
class Stop:
    pass


@dataclass(frozen=True)
class Ready:
    pid: int
    entered: float
    loaded: float
    load_seconds: float
    gpu_name: str
    gpu_uuid: str
    base_sha256: str | None


@dataclass(frozen=True)
class Heartbeat:
    pass


@dataclass(frozen=True)
class Stopping:
    pass


@dataclass(frozen=True)
class BootFailed:
    error: str


@dataclass(frozen=True)
class Started:
    assignment: str
    started_at: float = field(default_factory=perf_counter)


@dataclass(frozen=True)
class Step:
    assignment: str
    number: int
    loss: float


@dataclass(frozen=True)
class Completed:
    assignment: str
    steps: int
    training: dict[str, int | float | tuple[float, ...]]
    model_load_count: int
    base_sha256: str | None


@dataclass(frozen=True)
class Failed:
    assignment: str
    error: str


@dataclass(frozen=True)
class SharedBatch:
    metrics: dict


EventPayload = Ready | Heartbeat | Stopping | BootFailed | Started | Step | Completed | Failed | SharedBatch


@dataclass(frozen=True)
class WorkerEvent:
    generation: int
    payload: EventPayload


def frozen_digest(base) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name, parameter in base.named_parameters():
        digest.update(name.encode())
        digest.update(memoryview(parameter.detach().cpu().contiguous().numpy()).cast("B"))
    return digest.hexdigest()


def read_assignment(command):
    from .data import EncodedExample
    from .schema import TrainingRequest

    body = json.loads(command.payload.read_bytes())
    job = TrainingRequest.model_validate(body["training"])
    rows = tuple(EncodedExample(tuple(ids), tuple(labels)) for ids, labels in body["rows"])
    return job, rows


def shared_loop(trainer, pipe, send, digest, capacity):
    from .shared_training import SharedCompletion

    def admit(command):
        steps = 0

        def progress(loss):
            nonlocal steps
            steps += 1
            send(Step(command.assignment, steps, loss))

        send(Started(command.assignment))
        try:
            job, rows = read_assignment(command)
            trainer.admit(command.assignment, job, rows, command.candidate, progress, tier=command.tier)
        except (OSError, RuntimeError, ValueError) as exc:
            send(Failed(command.assignment, type(exc).__name__))

    while True:
        if not trainer.active:
            command = pipe.recv()
            if isinstance(command, Stop):
                return
            admit(command)
            # Wait once when starting an idle group. Subsequent refills are non-blocking.
            if trainer.active:
                pipe.poll(0.08)
        while pipe.poll():
            command = pipe.recv()
            if isinstance(command, Stop):
                return
            if len(trainer.active) >= capacity:
                raise RuntimeError("worker received more assignments than capacity")
            admit(command)
        for result in trainer.tick():
            if isinstance(result, SharedCompletion):
                after = frozen_digest(trainer.base) if digest is not None else None
                if digest != after:
                    raise RuntimeError("frozen base digest changed")
                send(Completed(result.assignment, result.steps, result.report, trainer.model_load_count, after))
            else:
                send(Failed(result.assignment, result.reason))


def defer_group_termination() -> None:
    """Leave a process-group SIGTERM to the coordinator's acknowledged Stop.

    The official wrapper starts `run.sh` with setsid, sends SIGTERM to the whole
    process group and sends SIGKILL to the group 5 s later. Workers share that
    group, so the default SIGTERM action killed them before the coordinator could
    send Stop. The coordinator still stops them within its grace period. A closed
    pipe or the group SIGKILL ends a worker if the coordinator cannot.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def cuda_worker(config: WorkerConfig, pipe: Connection) -> None:
    defer_group_termination()
    entered = perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = config.visible
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    send_lock = Lock()
    stopped = Event()

    def send(payload: EventPayload) -> None:
        with send_lock:
            pipe.send(WorkerEvent(config.generation, payload))

    def heartbeat() -> None:
        while not stopped.wait(2):
            try:
                send(Heartbeat())
            except (OSError, EOFError):
                return

    pulse = Thread(target=heartbeat, daemon=True)
    try:
        try:
            import torch

            from .training import SingleAdapterTrainer

            if torch.cuda.device_count() != 1:
                raise RuntimeError("worker must see exactly one CUDA device")
            torch.cuda.set_device(0)
            device = torch.device("cuda:0")
            properties = torch.cuda.get_device_properties(device)
            load_start = perf_counter()
            if config.capacity > 1:
                from .shared_training import SharedTrainer

                trainer = SharedTrainer(
                    config.model_path, device, config.pad_id, profile=config.audit,
                    supervised_head=config.shared_options.supervised_head,
                    token_budget=config.shared_options.token_budget,
                    actual_lengths=config.shared_options.actual_lengths,
                    causal_sdpa=config.shared_options.causal_sdpa,
                    limit_padding=config.shared_options.limit_padding,
                    length_aware=config.shared_options.length_aware,
                    fused_adamw=config.shared_options.fused_adamw,
                    prioritize_steps=config.shared_options.prioritize_steps,
                    grouped_lora=config.shared_options.grouped_lora,
                    contiguous_lora=config.shared_options.contiguous_lora,
                    selective_contiguous=config.shared_options.selective_contiguous,
                    lora_compute=config.shared_options.lora_compute,
                    fused_residual=config.shared_options.fused_residual,
                    join_residuals=config.shared_options.join_residuals,
                    shape_lookahead=config.shared_options.shape_lookahead,
                    fast_width_guard=config.shared_options.fast_width_guard,
                    fast_rows_first=config.shared_options.fast_rows_first,
                    grouped_autograd=config.shared_options.grouped_autograd,
                    split_routing=config.shared_options.split_routing,
                    foreach_unscale=config.shared_options.foreach_unscale,
                    record_batch=(lambda metrics: send(SharedBatch(metrics)))
                    if config.audit or config.shared_options.profile_batches else None,
                )
            else:
                trainer = SingleAdapterTrainer(config.model_path, device, config.pad_id, profile=config.audit)
            torch.cuda.synchronize(device)
            loaded = perf_counter()
            digest = frozen_digest(trainer.base) if config.audit else None
        except Exception as exc:
            traceback.print_exc()
            send(BootFailed(type(exc).__name__))
            return
        send(Ready(
            os.getpid(), entered, loaded, loaded - load_start, properties.name,
            str(getattr(properties, "uuid", "")), digest,
        ))
        pulse.start()

        if config.capacity > 1:
            try:
                shared_loop(trainer, pipe, send, digest, config.capacity)
            finally:
                trainer.model.close()
            stopped.set()
            send(Stopping())
            del trainer
            return

        while isinstance(command := pipe.recv(), Assign):
            steps = 0

            def progress(loss: float) -> None:
                nonlocal steps
                steps += 1
                send(Step(command.assignment, steps, loss))

            send(Started(command.assignment))
            try:
                job, rows = read_assignment(command)
                report = trainer(job, rows, command.candidate, progress)
                after = frozen_digest(trainer.base) if config.audit else None
                if digest != after:
                    raise RuntimeError("frozen base digest changed")
                send(Completed(command.assignment, steps, asdict(report), trainer.model_load_count, after))
            except Exception as exc:
                send(Failed(command.assignment, type(exc).__name__))
        if isinstance(command, Stop):
            stopped.set()
            send(Stopping())
            del trainer
    except (OSError, EOFError):
        return
    finally:
        stopped.set()
        if pulse.is_alive():
            pulse.join(timeout=0.25)
        pipe.close()
