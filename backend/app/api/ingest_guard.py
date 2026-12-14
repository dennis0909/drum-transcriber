"""Duplicate detection (audio sha1, canonical URL) and orphan project reporting for batch ingestion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import parse_qs, urlparse

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac")
HASH_CACHE = "source.sha1.json"
URL_FILE = "source_url.json"


def find_source(project_dir: Path) -> Optional[Path]:
    for ext in AUDIO_EXTS:
        cand = project_dir / f"source{ext}"
        if cand.exists():
            return cand
    return None


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def project_source_sha1(project_dir: Path) -> Optional[str]:
    """sha1 of the project's source audio, cached next to it (keyed by size + mtime) so it is computed once."""
    src = find_source(project_dir)
    if src is None:
        return None
    st = src.stat()
    cache = project_dir / HASH_CACHE
    try:
        c = json.loads(cache.read_text(encoding="utf-8"))
        if c.get("size") == st.st_size and c.get("mtime_ns") == st.st_mtime_ns:
            return str(c["sha1"])
    except Exception:
        pass
    digest = sha1_of(src)
    try:
        cache.write_text(json.dumps({"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha1": digest}), encoding="utf-8")
    except OSError:
        pass
    return digest


def canonical_url(url: str) -> str:
    """Stable key for 'the same link': scheme/www/fragment dropped, YouTube links reduced to the video id."""
    p = urlparse(url.strip())
    host = (p.hostname or "").lower()
    for prefix in ("www.", "m."):
        host = host.removeprefix(prefix)
    if host == "youtu.be":
        return f"youtube:{p.path.strip('/').split('/')[0]}"
    if host.endswith("youtube.com") or host == "youtube-nocookie.com":
        vid = (parse_qs(p.query).get("v") or [""])[0]
        parts = [x for x in p.path.split("/") if x]
        if not vid and len(parts) >= 2 and parts[0] in ("shorts", "embed", "live"):
            vid = parts[1]
        if vid:
            return f"youtube:{vid}"
    query = "&".join(sorted(p.query.split("&"))) if p.query else ""
    return f"{host}{p.path.rstrip('/')}" + (f"?{query}" if query else "")


def write_source_url(project_dir: Path, url: str) -> None:
    (project_dir / URL_FILE).write_text(json.dumps({"url": url, "canonical": canonical_url(url)}), encoding="utf-8")


def _eligible(root: Path, active_ids: Iterable[str]) -> list[Path]:
    """Projects that count as 'already in the library': finished (score.json) or currently queued/running."""
    active = set(active_ids)
    out = []
    for sub in sorted(root.iterdir()) if root.exists() else []:
        if sub.is_dir() and ((sub / "score.json").exists() or sub.name in active):
            out.append(sub)
    return out


def find_duplicate_audio(root: Path, digest: str, active_ids: Iterable[str], exclude: Optional[str] = None) -> Optional[str]:
    for sub in _eligible(root, active_ids):
        if sub.name != exclude and project_source_sha1(sub) == digest:
            return sub.name
    return None


def find_duplicate_url(root: Path, url: str, active_ids: Iterable[str], exclude: Optional[str] = None) -> Optional[str]:
    key = canonical_url(url)
    for sub in _eligible(root, active_ids):
        if sub.name == exclude:
            continue
        try:
            if json.loads((sub / URL_FILE).read_text(encoding="utf-8")).get("canonical") == key:
                return sub.name
        except Exception:
            continue
    return None


def find_orphans(root: Path, active_ids: Iterable[str]) -> list[dict]:
    """Project dirs with a source file but no score.json and no queued/running job. Reported only, never deleted."""
    active = set(active_ids)
    out = []
    for sub in sorted(root.iterdir()) if root.exists() else []:
        if not sub.is_dir() or (sub / "score.json").exists() or sub.name in active:
            continue
        src = find_source(sub)
        if src is None:
            continue
        st = src.stat()
        out.append({"project_id": sub.name, "source_file": src.name, "size_bytes": st.st_size, "modified_at": st.st_mtime})
    return out
