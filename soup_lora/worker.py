import json
import os
import traceback
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter


@dataclass(frozen=True)
class WorkerConfig:
    index: int
    generation: int
    visible: str
    model_path: Path
    pad_id: int
    audit: bool


@dataclass(frozen=True)
class Assign:
    assignment: str
    payload: Path
    candidate: Path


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


EventPayload = Ready | Heartbeat | Stopping | BootFailed | Started | Step | Completed | Failed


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


def cuda_worker(config: WorkerConfig, pipe: Connection) -> None:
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

            from .data import EncodedExample
            from .schema import TrainingRequest
            from .training import SingleAdapterTrainer

            if torch.cuda.device_count() != 1:
                raise RuntimeError("worker must see exactly one CUDA device")
            torch.cuda.set_device(0)
            device = torch.device("cuda:0")
            properties = torch.cuda.get_device_properties(device)
            load_start = perf_counter()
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

        while isinstance(command := pipe.recv(), Assign):
            steps = 0

            def progress(loss: float) -> None:
                nonlocal steps
                steps += 1
                send(Step(command.assignment, steps, loss))

            send(Started(command.assignment))
            try:
                body = json.loads(command.payload.read_bytes())
                job = TrainingRequest.model_validate(body["training"])
                rows = tuple(
                    EncodedExample(tuple(ids), tuple(labels)) for ids, labels in body["rows"]
                )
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
