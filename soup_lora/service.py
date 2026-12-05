import asyncio
import hashlib
import hmac
import logging
import secrets
from collections import Counter
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from time import perf_counter, time
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from .data import EncodedExample, InvalidExample
from .schema import AcceptedJob, JobRequest, JobStatus
from .telemetry import event

logger = logging.getLogger(__name__)
Rows = tuple[EncodedExample, ...]
Prepare = Callable[[JobRequest], Rows]
Train = Callable[[JobRequest, Rows, Path, Callable[[float], None]], None]
Authorization = Annotated[str | None, Header()]


@dataclass
class Job:
    job_id: str
    token_digest: bytes
    archive: Path
    status: JobStatus


@dataclass(frozen=True)
class Work:
    job: Job
    request: JobRequest
    rows: Rows
    queued_at: float | None = None


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


class RegistryService:
    def __init__(self, prepare: Prepare, artifacts: Path):
        self.prepare = prepare
        self.artifacts = artifacts
        self.jobs: dict[str, Job] = {}
        self.lock = Lock()

    def submit(self, request: JobRequest) -> AcceptedJob:
        prepare_started = perf_counter()
        try:
            rows = self.prepare(request)
        except InvalidExample:
            event("prepare_rejected", seconds=perf_counter() - prepare_started,
                  examples=len(request.examples))
            raise
        prepare_seconds = perf_counter() - prepare_started
        if len(rows) != len(request.examples):
            raise RuntimeError("preparation lost submitted examples")
        token = secrets.token_urlsafe(32)
        total = ((len(rows) + request.train.batch_size - 1) // request.train.batch_size) * request.train.epochs
        with self.lock:
            job_id = secrets.token_hex(16)
            while job_id in self.jobs:
                job_id = secrets.token_hex(16)
            job = Job(
                job_id,
                _digest(token),
                self.artifacts / job_id / "adapter.tar",
                JobStatus(status="queued", done_steps=0, total_steps=total, loss=None, done_at=None),
            )
            self.jobs[job_id] = job
            self.enqueue(Work(job, request, rows, perf_counter()))
        window = self.fast_window(request, rows) if request.tier == "fast" else 360
        deadline = time() + window
        event("prepare_complete", job_id=job_id, seconds=prepare_seconds,
              examples=len(rows), supervised_tokens=sum(row.supervised_tokens for row in rows))
        return AcceptedJob(job_id=job_id, token=token, tier=request.tier, deadline=deadline)

    def fast_window(self, request: JobRequest, rows: Rows) -> float:
        return 60

    def authorized(self, job_id: str, authorization: str | None) -> tuple[JobStatus, Path]:
        parts = authorization.split() if authorization else []
        token = parts[1] if len(parts) == 2 and parts[0].lower() == "bearer" else None
        supplied = _digest(token or "")
        with self.lock:
            job = self.jobs.get(job_id)
            matched = hmac.compare_digest(supplied, job.token_digest if job else bytes(32))
            if job is None or token is None or not matched:
                raise HTTPException(404, "job not found")
            return job.status, job.archive

    def stats(self) -> dict[str, int]:
        with self.lock:
            counts = Counter(job.status.status for job in self.jobs.values())
        return {state: counts[state] for state in ("queued", "running", "done", "failed")}


class JobService(RegistryService):
    def __init__(self, prepare: Prepare, train: Train, artifacts: Path):
        super().__init__(prepare, artifacts)
        self.train = train
        self.queue: Queue[Work | None] = Queue()
        self.worker = Thread(target=self._run, name="single-adapter-trainer")

    def enqueue(self, work: Work) -> None:
        self.queue.put(work)

    def ready(self) -> bool:
        return self.worker.is_alive()

    def start(self) -> None:
        self.worker.start()

    def stop(self) -> None:
        self.queue.put(None)
        self.worker.join()

    def _run(self) -> None:
        while (work := self.queue.get()) is not None:
            self._execute(work)

    def _execute(self, work: Work) -> None:
        job = work.job
        with self.lock:
            job.status = job.status.model_copy(update={"status": "running"})

        def progress(loss: float) -> None:
            with self.lock:
                if job.status.done_steps >= job.status.total_steps:
                    raise RuntimeError("too many optimizer updates")
                job.status = job.status.model_copy(
                    update={"done_steps": job.status.done_steps + 1, "loss": loss}
                )

        try:
            self.train(work.request, work.rows, job.archive, progress)
            if not job.archive.is_file() or job.status.done_steps != job.status.total_steps:
                raise RuntimeError("trainer returned before completing and publishing the adapter")
            with self.lock:
                job.status = job.status.model_copy(update={"status": "done", "done_at": time()})
        except Exception as exc:
            logger.error("Job %s failed (%s)", job.job_id, type(exc).__name__)
            with self.lock:
                job.status = job.status.model_copy(update={"status": "failed"})


def create_app(prepare: Prepare, train: Train, artifacts: Path) -> FastAPI:
    return create_service_app(JobService(prepare, train, artifacts))


def create_service_app(service: RegistryService) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        service.start()
        try:
            yield
        finally:
            try:
                await asyncio.to_thread(service.stop)
            finally:
                close = getattr(service.prepare, "close", None)
                if callable(close):
                    await asyncio.to_thread(close)

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError):
        return JSONResponse({"detail": "invalid job"}, status_code=400)

    @app.post("/v1/jobs")
    def submit(request: JobRequest) -> AcceptedJob:
        started = perf_counter()
        try:
            accepted = service.submit(request)
        except InvalidExample as exc:
            event("api_post_timing", status_code=400, seconds=perf_counter() - started,
                  examples=len(request.examples))
            raise HTTPException(400, "invalid job") from exc
        event("api_post_timing", status_code=200, job_id=accepted.job_id,
              seconds=perf_counter() - started, examples=len(request.examples))
        return accepted

    @app.get("/v1/jobs/{job_id}")
    def status(job_id: str, authorization: Authorization = None) -> JobStatus:
        status, _ = service.authorized(job_id, authorization)
        return status

    @app.get("/v1/jobs/{job_id}/adapter")
    def adapter(job_id: str, authorization: Authorization = None) -> FileResponse:
        status, archive = service.authorized(job_id, authorization)
        if status.status != "done":
            raise HTTPException(409, "adapter not ready")
        return FileResponse(archive, media_type="application/x-tar", filename="adapter.tar")

    @app.get("/v1/stats")
    def stats() -> dict[str, int]:
        if not service.ready():
            raise HTTPException(503, "workers not ready")
        return service.stats()

    return app
