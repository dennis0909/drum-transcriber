"""Atomic JSON persistence of the job queue (``<data dir>/jobs/queue.json``)."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FINISHED_KEEP = 300
FINISHED_STATES = {"done", "error", "cancelled"}


def save_records(path: Path, records: list[dict[str, Any]]) -> None:
    """Write records atomically; finished jobs beyond the newest FINISHED_KEEP are dropped."""
    active = [r for r in records if r["job"]["status"] not in FINISHED_STATES]
    finished = sorted((r for r in records if r["job"]["status"] in FINISHED_STATES), key=lambda r: r["job"]["created_at"])
    keep = active + finished[-FINISHED_KEEP:]
    keep.sort(key=lambda r: r["job"]["created_at"])
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".queue-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"version": 1, "jobs": keep}, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [r for r in data.get("jobs", []) if isinstance(r, dict) and "job" in r and "payload" in r]
    except Exception:
        logger.exception("Unreadable job queue file %s; starting with an empty queue", path)
        return []
