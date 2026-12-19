"""Storage readiness checks must never create a substitute for a missing volume."""
import json
import os
from pathlib import Path

from fastapi import HTTPException

LINKS = ("data/projects", "data/benchmarks", "data/closed_loop", "model_cache", "experiments")
MESSAGE = "外接儲存裝置未連接或資料路徑失效。請接回原硬碟並重新整理。"


class StorageUnavailable(HTTPException):
    def __init__(self):
        super().__init__(503, MESSAGE, headers={"Cache-Control": "no-store", "Retry-After": "5"})


def check_path(path: Path):
    """A fresh local installation may lack the directory, but never follow a dangling link."""
    for entry in (path, *path.parents):
        if (entry.is_symlink() or entry.exists()) and not entry.is_dir():
            raise StorageUnavailable()
        if entry.parent == Path("/Volumes") and not os.path.ismount(entry):
            raise StorageUnavailable()


def check_binding(repo: Path, root: Path, mount: Path):
    if (not root.is_absolute() or not mount.is_absolute() or not os.path.ismount(mount)
            or not root.is_relative_to(mount) or root.resolve(strict=True) != root
            or root.stat().st_dev != mount.stat().st_dev):
        raise StorageUnavailable()
    for relative in LINKS:
        link = repo / relative
        target = root / relative
        if (not link.is_symlink() or link.resolve(strict=True) != target
                or not target.is_dir() or target.stat().st_dev != mount.stat().st_dev):
            raise StorageUnavailable()


def check_storage(repo: Path, projects: Path):
    try:
        if projects != repo / "data/projects":
            check_path(projects)
            return
        config = repo / "data/ssd.json"
        if config.exists() or config.is_symlink():
            binding = json.loads(config.read_text())
            root, mount = Path(binding["root"]), Path(binding["mount"])
            check_binding(repo, root, mount)
            if (root / ".drumforge-volume").read_text().strip() != binding["uuid"]:
                raise StorageUnavailable()
        else:
            for relative in LINKS:
                path = repo / relative
                if path.is_symlink():
                    check_path(path.resolve(strict=True))
            check_path(projects)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise StorageUnavailable() from exc
