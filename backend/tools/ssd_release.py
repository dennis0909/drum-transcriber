"""macOS APFS library backups and staged, reversible releases. Run from backend/."""
import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import socket
import subprocess
import tempfile

from app.storage import check_binding, check_storage


def volume(root):
    root = root.resolve(strict=True)
    mount = next((p for p in root.parents if os.path.ismount(p)), None)
    if mount is None:
        raise ValueError("Volume not mounted")
    if mount.parent != Path("/Volumes"):
        raise ValueError("Expected an external volume below /Volumes")
    info = plistlib.loads(subprocess.check_output(["diskutil", "info", "-plist", str(mount)]))
    if info["FilesystemType"] != "apfs" or info["MountPoint"] != str(mount):
        raise ValueError("External APFS volume required")
    return dict(root=str(root), mount=str(mount), uuid=info["VolumeUUID"])


def bind(repo, root):
    binding = volume(root)
    check_binding(repo, root, Path(binding["mount"]))
    marker = root / ".drumforge-volume"
    config = repo / "data/ssd.json"
    for path, data in [(marker, binding["uuid"]), (config, json.dumps(binding, indent=2))]:
        if path.is_symlink():
            raise ValueError("Refusing symlink in volume configuration")
        if path.exists():
            if path.read_text().strip() != data:
                raise ValueError("Existing volume binding differs")
        else:
            with path.open("x") as stream:
                stream.write(data + "\n")


def manifest(folder):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Expected real directory")
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink() or path.stat().st_dev != folder.stat().st_dev:
            raise ValueError("Nested link or volume")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("Not a regular file")
        with path.open("rb") as stream:
            files[str(path.relative_to(folder))] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not any(k.endswith("/score.json") and k.count("/") == 1 for k in files):
        raise ValueError("Empty library")
    return files


def clone(root, kind):
    live = root / "data/projects"
    before = manifest(live)
    target = Path(tempfile.mkdtemp(prefix="library-", dir=root / kind))
    subprocess.run(["cp", "-cRp", live, target / "projects"], check=True)
    if manifest(target / "projects") != before:
        raise ValueError("Snapshot differs from source")
    (target / "baseline.json").write_text(json.dumps(before, sort_keys=True))
    return target


def exchange(a, b):
    if a.is_symlink() or b.is_symlink() or a.stat().st_dev != b.stat().st_dev:
        raise ValueError("Exchange requires real directories on one volume")
    swap = ctypes.CDLL(None, use_errno=True).renamex_np
    swap.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    swap.restype = ctypes.c_int
    if swap(os.fsencode(a), os.fsencode(b), 2):  # RENAME_SWAP
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def validate(root, stage):
    if (stage.is_symlink() or stage.resolve(strict=True).parent != root / "staging"
            or not stage.name.startswith("library-")):
        raise ValueError("Invalid staging location")
    baseline = json.loads((stage / "baseline.json").read_text())
    candidate = stage / "projects"
    after = manifest(candidate)
    # Only active scores and rendered outputs can change. Keep all edits,
    # project IDs, source media, playlists and history, including hidden files.
    if not baseline.keys() <= after.keys():
        raise ValueError("Missing files")
    for key, digest in after.items():
        if baseline.get(key) == digest:
            continue
        parts = Path(key).parts
        if (len(parts) < 2 or f"{parts[0]}/score.json" not in baseline or
                not (parts[1:] == ("score.json",) or parts[1] == "exports")):
            raise ValueError("Protected input changed")
    from app.models.score import ScoreDocument
    for score in candidate.glob("*/score.json"):
        doc = ScoreDocument.model_validate_json(score.read_bytes())
        if not doc.bars or (score.parent / ".exports-pending").exists():
            raise ValueError("Incomplete score")
        for value in doc.exports.values():
            file = score.parent / "exports" / Path(value).name
            if not file.is_file() or not file.stat().st_size:
                raise ValueError("Missing export")
    return baseline, after


def publish(root, stage):
    baseline, after = validate(root, stage)
    if after != json.loads((stage / "verified.json").read_text()):
        raise ValueError("Candidate changed since verification")
    backup = clone(root, "backups")
    if json.loads((backup / "baseline.json").read_text()) != baseline:
        raise ValueError("Live library changed since staging")
    print("Backup", backup, flush=True)
    live, candidate = root / "data/projects", stage / "projects"
    exchange(live, candidate)
    try:
        if manifest(live) != after or manifest(candidate) != baseline:
            raise ValueError("Post-exchange check failed")
    except BaseException:
        exchange(live, candidate)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["bind", "backup", "stage", "verify", "publish"])
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--stage", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    if args.action == "bind":
        if not args.root:
            parser.error("bind requires --root")
        bind(repo, args.root)
    binding = json.loads((repo / "data/ssd.json").read_text())
    root = Path(binding["root"])
    if volume(root) != binding:
        raise ValueError("Unexpected SSD")
    check_storage(repo, repo / "data/projects")
    for name in ("backups", "staging"):
        path = root / name
        if not path.is_dir() or path.is_symlink() or path.stat().st_dev != root.stat().st_dev:
            raise ValueError("Unsafe backup/staging location")
    if args.action == "bind":
        return
    with (root / ".release.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action in ("backup", "stage"):
            print(clone(root, "backups" if args.action == "backup" else "staging"))
            return
        if not args.stage:
            parser.error("--stage required")
        if args.action == "verify":
            _, files = validate(root, args.stage)
            with (args.stage / "verified.json").open("x") as out:
                json.dump(files, out, sort_keys=True)
            return
        with socket.socket() as guard, (repo / "data/.heavy_work.lock").open("a") as heavy:
            guard.bind(("127.0.0.1", 8000))
            fcntl.flock(heavy, fcntl.LOCK_EX | fcntl.LOCK_NB)
            jobs = json.loads((repo / "data/jobs/queue.json").read_text())["jobs"]
            if any(row["job"]["status"] not in {"done", "error", "cancelled"} for row in jobs):
                raise ValueError("Job queue is busy")
            publish(root, args.stage)


if __name__ == "__main__":
    main()
