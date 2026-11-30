import json
import logging
from time import perf_counter

logger = logging.getLogger("soup_lora.events")


def event(kind: str, **fields) -> None:
    logger.info("SOUP_EVENT %s", json.dumps({"event": kind, "at": perf_counter(), **fields}))
