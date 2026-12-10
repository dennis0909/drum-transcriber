"""API endpoints for managing custom song ordering and playlists (grouping)."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.api.library_store import (
    LibraryState,
    PlaylistItem,
    create_playlist,
    delete_playlist,
    load_library_state,
    set_playlist_order,
    set_song_order,
    update_playlist,
)

router = APIRouter(prefix="/library", tags=["library"])


class SongOrderUpdateRequest(BaseModel):
    song_ids: list[str]


class PlaylistCreateRequest(BaseModel):
    name: str
    song_ids: list[str] = Field(default_factory=list)


class PlaylistUpdateRequest(BaseModel):
    name: Optional[str] = None
    song_ids: Optional[list[str]] = None


class PlaylistOrderUpdateRequest(BaseModel):
    playlist_ids: list[str]


@router.get("", response_model=LibraryState)
async def get_library_state() -> LibraryState:
    return load_library_state(prune=True)


@router.put("/order", response_model=LibraryState)
async def update_song_order(payload: SongOrderUpdateRequest) -> LibraryState:
    return set_song_order(payload.song_ids)


@router.post("/playlists", response_model=PlaylistItem)
async def create_library_playlist(payload: PlaylistCreateRequest) -> PlaylistItem:
    try:
        return create_playlist(name=payload.name, song_ids=payload.song_ids)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/playlists/{playlist_id}", response_model=PlaylistItem)
async def update_library_playlist(playlist_id: str, payload: PlaylistUpdateRequest) -> PlaylistItem:
    try:
        return update_playlist(playlist_id=playlist_id, name=payload.name, song_ids=payload.song_ids)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="找不到指定播放清單。") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/playlists-order", response_model=LibraryState)
async def update_library_playlists_order(payload: PlaylistOrderUpdateRequest) -> LibraryState:
    return set_playlist_order(payload.playlist_ids)


@router.delete("/playlists/{playlist_id}")
async def remove_library_playlist(playlist_id: str) -> dict[str, str]:
    if not delete_playlist(playlist_id):
        raise HTTPException(status_code=404, detail="找不到指定播放清單。")
    return {"deleted": playlist_id}
