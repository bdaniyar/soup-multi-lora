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
from time import time
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from .data import EncodedExample, InvalidExample
from .schema import AcceptedJob, JobRequest, JobStatus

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


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


class JobService:
    def __init__(self, prepare: Prepare, train: Train, artifacts: Path):
        self.prepare = prepare
        self.train = train
        self.artifacts = artifacts
        self.jobs: dict[str, Job] = {}
        self.lock = Lock()
        self.queue: Queue[Work | None] = Queue()
        self.worker = Thread(target=self._run, name="single-adapter-trainer")

    def submit(self, request: JobRequest) -> AcceptedJob:
        rows = self.prepare(request)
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
            self.queue.put(Work(job, request, rows))
        # Phase 1 uses the published minimum fast window as its estimate.
        window = 60 if request.tier == "fast" else 360
        return AcceptedJob(job_id=job_id, token=token, tier=request.tier, deadline=time() + window)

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
    service = JobService(prepare, train, artifacts)

    @asynccontextmanager
    async def lifespan(_app):
        service.worker.start()
        try:
            yield
        finally:
            service.queue.put(None)
            await asyncio.to_thread(service.worker.join)

    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError):
        return JSONResponse({"detail": "invalid job"}, status_code=400)

    @app.post("/v1/jobs")
    def submit(request: JobRequest) -> AcceptedJob:
        try:
            return service.submit(request)
        except InvalidExample as exc:
            raise HTTPException(400, "invalid job") from exc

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
        return service.stats()

    return app
