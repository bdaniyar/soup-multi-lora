from copy import deepcopy
import json
import logging
from io import BytesIO
from threading import Event
from time import monotonic, sleep, time
import tarfile

import pytest
from fastapi.testclient import TestClient

from soup_lora.archive import ADAPTER_FILES, publish_archive
from soup_lora.data import EncodedExample, InvalidExample
from soup_lora.service import create_app


def prepare(job):
    return tuple(EncodedExample((1, 2), (-100, 2)) for _ in job.examples)


def wait_until(client, job, state):
    end = monotonic() + 5
    while monotonic() < end:
        response = client.get(f"/v1/jobs/{job['job_id']}", headers=auth(job))
        if response.json()["status"] == state:
            return response.json()
        sleep(0.01)
    pytest.fail(f"job did not reach {state}")


def auth(job):
    return {"Authorization": "Bearer " + job["token"]}


def soup_events(caplog):
    events = []
    for record in caplog.records:
        marker = "SOUP_EVENT "
        if marker in record.message:
            events.append(json.loads(record.message.split(marker, 1)[1]))
    return events


def test_status_and_atomic_archive_publication(tmp_path, payload, caplog):
    caplog.set_level(logging.INFO, logger="soup_lora.events")
    trained, release = Event(), Event()
    invocations = []

    def fake_trainer(job, rows, destination, progress):
        invocations.append((job.job_id, destination))
        for _ in range(((len(rows) + job.train.batch_size - 1) // job.train.batch_size) * job.train.epochs):
            progress(0.25)
        trained.set()
        assert release.wait(10)
        staging = destination.parent / "mock-model"
        staging.mkdir(parents=True)
        for name in ADAPTER_FILES:
            (staging / name).write_bytes(b"fixture")
        publish_archive(staging, destination)

    app = create_app(prepare, fake_trainer, tmp_path)
    with TestClient(app) as client:
        try:
            response = client.post("/v1/jobs", json=payload)
            assert response.status_code == 200
            first = response.json()
            assert set(first) == {"job_id", "token", "tier", "deadline"}
            assert first["job_id"] != payload["job_id"]
            assert first["tier"] == "fast" and 55 < first["deadline"] - time() <= 60
            assert trained.wait(5)
            second = client.post("/v1/jobs", json=payload).json()
            assert len({first["job_id"], second["job_id"]}) == 2
            assert len({first["token"], second["token"]}) == 2
            jid = first["job_id"]
            first_status = wait_until(client, first, "running")
            assert first_status == {
                "status": "running", "done_steps": 4, "total_steps": 4, "loss": 0.25, "done_at": None,
            }
            assert wait_until(client, second, "queued")["done_steps"] == 0
            download = f"/v1/jobs/{jid}/adapter"
            assert client.get(download, headers=auth(first)).status_code == 409
            assert client.get("/v1/stats").json() == {"queued": 1, "running": 1, "done": 0, "failed": 0}
            for path in [f"/v1/jobs/{jid}", download]:
                expected = client.get(path.replace(jid, "unknown"), headers=auth(first))
                assert expected.status_code == 404
                for headers in ({}, auth(second), {"Authorization": "Bearer bad"}, {"Authorization": "Basic bad"}):
                    response = client.get(path, headers=headers)
                    assert (response.status_code, response.content) == (404, expected.content)
        finally:
            release.set()
        done = wait_until(client, first, "done")
        assert done["done_steps"] == 4 and done["done_at"] > 0
        response = client.get(download, headers=auth(first))
        assert response.status_code == 200 and response.headers["content-type"] == "application/x-tar"
        with tarfile.open(fileobj=BytesIO(response.content), mode="r:") as tar:
            assert tar.getnames() == list(ADAPTER_FILES)
            assert all(member.isreg() for member in tar.getmembers())
        assert client.get(download, headers=auth(second)).status_code == 404
        wait_until(client, second, "done")
        assert [item[0] for item in invocations] == [payload["job_id"], payload["job_id"]]
        assert invocations[0][1] != invocations[1][1]
    records = soup_events(caplog)
    posted = {row["job_id"]: row for row in records
              if row["event"] == "api_post_timing" and row["status_code"] == 200}
    prepared = {row["job_id"]: row for row in records if row["event"] == "prepare_complete"}
    assert set(posted) == {first["job_id"], second["job_id"]}
    assert set(prepared) == set(posted)
    assert all(prepared[job_id]["seconds"] <= posted[job_id]["seconds"]
               for job_id in posted)


@pytest.mark.parametrize(
    "key,nested,value",
    [
        ("tier", None, "premium"),
        ("lora", "r", 3),
        ("lora", "r", 65),
        ("lora", "alpha", 16),
        ("lora", "targets", ["q_proj", "q_proj"]),
        ("lora", "targets", ["embeddings"]),
        ("train", "seed", True),
        ("train", "lr", 0.001),
        ("train", "batch_size", 0),
        ("train", "epochs", 3),
        ("train", "max_len", 1025),
        ("examples", None, [{"instruction": "missing output"}]),
        ("examples", None, []),
    ],
)
def test_invalid_api_job_is_400(tmp_path, payload, key, nested, value):
    body = deepcopy(payload)
    if nested is None:
        body[key] = value
    else:
        body[key][nested] = value
    with TestClient(create_app(prepare, lambda *_: pytest.fail("unexpected training"), tmp_path)) as client:
        assert client.post("/v1/jobs", json=body).json() == {"detail": "invalid job"}
        assert client.post("/v1/jobs", json=body).status_code == 400


def test_bad_json_and_failed_training(tmp_path, payload):
    def fail_training(*_):
        raise FloatingPointError("test-only failure")

    with TestClient(create_app(prepare, fail_training, tmp_path)) as client:
        assert client.post("/v1/jobs", content=b"{", headers={"Content-Type": "application/json"}).status_code == 400
        job = client.post("/v1/jobs", json=payload).json()
        state = wait_until(client, job, "failed")
        assert state["done_steps"] == 0
        assert client.get(f"/v1/jobs/{job['job_id']}/adapter", headers=auth(job)).status_code == 409


def test_untrainable_examples_are_rejected_before_queue(tmp_path, payload, caplog):
    caplog.set_level(logging.INFO, logger="soup_lora.events")
    def reject(_):
        raise InvalidExample("no shifted answer tokens")

    with TestClient(create_app(reject, lambda *_: pytest.fail("unexpected training"), tmp_path)) as client:
        assert client.post("/v1/jobs", json=payload).status_code == 400
        assert client.get("/v1/stats").json() == {"queued": 0, "running": 0, "done": 0, "failed": 0}
    records = soup_events(caplog)
    assert any(row["event"] == "prepare_rejected" for row in records)
    assert any(row["event"] == "api_post_timing" and row["status_code"] == 400 for row in records)
