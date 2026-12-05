"""Serve DualService with CPU fixture workers for the process-group shutdown test.

Usage: python group_shutdown_service.py CONTROL_DIR PORT
The test starts this script in a new session and stops it like the official
wrapper: SIGTERM to the whole process group, then SIGKILL 5 s later.
"""

import logging
import sys
from pathlib import Path

import uvicorn

from soup_lora.dispatcher import DualService
from soup_lora.service import create_service_app
from soup_lora.worker import defer_group_termination
from test_dispatcher import fake_worker, prepare


def fixture_worker(config, pipe):
    if (config.model_path / "defer_sigterm").exists():
        defer_group_termination()
    fake_worker(config, pipe)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    control, port = Path(sys.argv[1]), int(sys.argv[2])
    service = DualService(prepare, control / "artifacts", control, 0, ("0", "1"), worker_target=fixture_worker)
    uvicorn.run(create_service_app(service), host="127.0.0.1", port=port, access_log=False)
