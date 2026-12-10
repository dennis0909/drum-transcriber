"""Thread-safe server-side persistence for custom song ordering and playlists."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from app.api.job_manager import get_projects_root

# Project ids are slugified titles, which keep CJK word characters (e.g. "向陽-x-森-drum").
VALID_SONG_ID_RE = re.compile(r"^\w[\w\-]{0,80}$")
_LIBRARY_LOCK = threading.Lock()


class PlaylistItem(BaseModel):
    """Named ordered group of song project IDs."""

    id: str
    name: str
    song_ids: list[str] = Field(default_factory=list)
    created_at: float
    updated_at: float


class LibraryState(BaseModel):
    """Persisted custom song order and user playlists under projects root."""

    song_order: list[str] = Field(default_factory=list)
    playlists: list[PlaylistItem] = Field(default_factory=list)


def _library_file() -> Path:
    return get_projects_root() / "_library.json"


def existing_song_ids() -> set[str]:
    """Return valid project directory names containing score.json."""
    root = get_projects_root()
    ids: set[str] = set()
    for sub in root.iterdir():
        if not sub.is_dir() or not VALID_SONG_ID_RE.fullmatch(sub.name):
            continue
        if (sub / "score.json").exists():
            ids.add(sub.name)
    return ids


def _dedup_valid_ids(raw_ids: list[str], valid_ids: set[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for sid in raw_ids:
        if sid in valid_ids and sid not in seen:
            seen.add(sid)
            cleaned.append(sid)
    return cleaned


def _validate_playlist_name(raw_name: str) -> str:
    name = (raw_name or "").strip()
    if not name or len(name) > 40:
        raise ValueError("播放清單名稱長度須介於 1 至 40 字元。")
    return name


def _read_state_unlocked(prune: bool) -> LibraryState:
    path = _library_file()
    if not path.exists():
        return LibraryState()
    try:
        state = LibraryState.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return LibraryState()

    if not prune:
        return state

    valid_ids = existing_song_ids()
    state.song_order = _dedup_valid_ids(state.song_order, valid_ids)
    for pl in state.playlists:
        pl.song_ids = _dedup_valid_ids(pl.song_ids, valid_ids)
    return state


def _write_state_unlocked(state: LibraryState) -> LibraryState:
    path = _library_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"_library.{uuid.uuid4().hex[:8]}.tmp.json")
    try:
        tmp_path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return state


def load_library_state(prune: bool = True) -> LibraryState:
    """Load persisted library state, optionally pruning deleted song IDs."""
    with _LIBRARY_LOCK:
        return _read_state_unlocked(prune=prune)


def save_library_state(state: LibraryState) -> LibraryState:
    """Atomically write library state to _library.json."""
    with _LIBRARY_LOCK:
        return _write_state_unlocked(state)


def set_song_order(song_ids: list[str]) -> LibraryState:
    """Persist custom song ordering, keeping any remaining valid songs at the tail."""
    with _LIBRARY_LOCK:
        state = _read_state_unlocked(prune=True)
        valid_ids = existing_song_ids()
        ordered = _dedup_valid_ids(song_ids, valid_ids)
        ordered_set = set(ordered)
        # Preserve any existing order for songs omitted from client payload.
        for sid in state.song_order:
            if sid in valid_ids and sid not in ordered_set:
                ordered.append(sid)
                ordered_set.add(sid)
        for sid in sorted(valid_ids):
            if sid not in ordered_set:
                ordered.append(sid)
                ordered_set.add(sid)
        state.song_order = ordered
        return _write_state_unlocked(state)


def create_playlist(name: str, song_ids: Optional[list[str]] = None) -> PlaylistItem:
    """Create and persist a new named playlist."""
    clean_name = _validate_playlist_name(name)
    now = time.time()
    with _LIBRARY_LOCK:
        state = _read_state_unlocked(prune=True)
        valid_ids = existing_song_ids()
        clean_songs = _dedup_valid_ids(song_ids or [], valid_ids)
        item = PlaylistItem(
            id=f"pl_{uuid.uuid4().hex[:8]}",
            name=clean_name,
            song_ids=clean_songs,
            created_at=now,
            updated_at=now,
        )
        state.playlists.append(item)
        _write_state_unlocked(state)
        return item


def update_playlist(
    playlist_id: str,
    name: Optional[str] = None,
    song_ids: Optional[list[str]] = None,
) -> PlaylistItem:
    """Rename and/or reorder/update songs in an existing playlist."""
    with _LIBRARY_LOCK:
        state = _read_state_unlocked(prune=True)
        target = next((pl for pl in state.playlists if pl.id == playlist_id), None)
        if target is None:
            raise KeyError(playlist_id)
        if name is not None:
            target.name = _validate_playlist_name(name)
        if song_ids is not None:
            target.song_ids = _dedup_valid_ids(song_ids, existing_song_ids())
        target.updated_at = time.time()
        _write_state_unlocked(state)
        return target


def set_playlist_order(playlist_ids: list[str]) -> LibraryState:
    """Persist custom display order for playlists."""
    with _LIBRARY_LOCK:
        state = _read_state_unlocked(prune=True)
        by_id = {pl.id: pl for pl in state.playlists}
        reordered: list[PlaylistItem] = []
        seen: set[str] = set()
        for pid in playlist_ids:
            if pid in by_id and pid not in seen:
                reordered.append(by_id[pid])
                seen.add(pid)
        for pl in state.playlists:
            if pl.id not in seen:
                reordered.append(pl)
                seen.add(pl.id)
        state.playlists = reordered
        return _write_state_unlocked(state)


def delete_playlist(playlist_id: str) -> bool:
    """Delete a playlist without deleting any underlying song projects."""
    with _LIBRARY_LOCK:
        state = _read_state_unlocked(prune=True)
        remaining = [pl for pl in state.playlists if pl.id != playlist_id]
        if len(remaining) == len(state.playlists):
            return False
        state.playlists = remaining
        _write_state_unlocked(state)
        return True


def remove_song_from_library(song_id: str) -> None:
    """Remove a deleted song ID from global order and all playlists."""
    with _LIBRARY_LOCK:
        path = _library_file()
        if not path.exists():
            return
        state = _read_state_unlocked(prune=False)
        changed = False
        if song_id in state.song_order:
            state.song_order = [sid for sid in state.song_order if sid != song_id]
            changed = True
        for pl in state.playlists:
            if song_id in pl.song_ids:
                pl.song_ids = [sid for sid in pl.song_ids if sid != song_id]
                pl.updated_at = time.time()
                changed = True
        if changed:
            _write_state_unlocked(state)
