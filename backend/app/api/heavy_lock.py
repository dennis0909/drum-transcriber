"""Cross-process exclusive lock for memory-heavy work (Demucs / DrumSep / ADTOF) on a 16 GB machine.

Any tool that runs the transcription pipeline outside the app must hold the same file lock
(``<data dir>/.heavy_work.lock``, advisory ``fcntl.flock``) while it does so.
"""

from __future__ import annotations

import fcntl
from pathlib import Path
from typing import Optional

LOCK_NAME = ".heavy_work.lock"


class HeavyWorkLock:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fh: Optional[object] = None

    def _open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return open(self.path, "a+")

    def try_acquire(self) -> bool:
        fh = self._open()
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.close()
            return False
        self._fh = fh
        return True

    def acquire(self) -> None:
        """Block until the lock is ours."""
        fh = self._open()
        fcntl.flock(fh, fcntl.LOCK_EX)
        self._fh = fh

    def release(self) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            fcntl.flock(fh, fcntl.LOCK_UN)
        finally:
            fh.close()  # type: ignore[attr-defined]


def lock_path_for(data_dir: Path) -> Path:
    return Path(data_dir) / LOCK_NAME
