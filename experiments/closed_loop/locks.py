"""Mutual exclusion for the memory-heavy stages (Audiveris, OMR batches, transcription pipeline) on a 16 GB Mac."""
from __future__ import annotations

import fcntl
import json
import time
import urllib.request
from contextlib import contextmanager
from typing import Iterator

from common import WORK_DIR

LOCK_PATH = WORK_DIR / ".pipeline.lock"
JOBS_URL = "http://127.0.0.1:8000/api/jobs"
BUSY = {"queued", "running", "pending", "processing"}


def app_busy() -> bool:
    """True if the user's app reports a queued/running job. Unreachable app counts as idle."""
    try:
        with urllib.request.urlopen(JOBS_URL, timeout=3) as r:
            data = json.load(r)
    except Exception:
        return False
    jobs = data if isinstance(data, list) else data.get("jobs", [])
    return any(str(j.get("status", "")).lower() in BUSY for j in jobs if isinstance(j, dict))


@contextmanager
def heavy_lock(wait_idle: bool = True, poll_s: float = 15.0, timeout_s: float = 3600.0) -> Iterator[None]:
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        t0 = time.time()
        while wait_idle and app_busy():
            if time.time() - t0 > timeout_s:
                raise TimeoutError("app jobs still queued/running")
            time.sleep(poll_s)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
