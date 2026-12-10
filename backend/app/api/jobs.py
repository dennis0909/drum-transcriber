"""Upload, URL ingestion, and SSE progress endpoints."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.job_manager import JobState, get_projects_root, job_manager
from app.pipeline.stage0_ingest import validate_audio_url

router = APIRouter(prefix="/jobs", tags=["jobs"])

ALLOWED_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac"}


class UrlJobRequest(BaseModel):
    url: str
    title: Optional[str] = None
    bpm_hint: Literal["auto", "1x", "2x"] = "auto"


@router.post("/upload", response_model=JobState)
async def create_upload_job(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    bpm_hint: Literal["auto", "1x", "2x"] = Form("auto"),
) -> JobState:
    filename = file.filename or "audio.mp3"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"不支援的音檔格式 ({ext})，請上傳 MP3 / WAV / M4A / FLAC / OGG。",
        )

    song_title = (title or "").strip() or Path(filename).stem or "未命名曲目"
    project_id = job_manager.allocate_project_id(song_title)
    project_dir = get_projects_root() / project_id
    project_dir.mkdir(parents=True, exist_ok=True)
    target_path = project_dir / f"source{ext}"

    try:
        with target_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
    finally:
        await file.close()

    if not target_path.exists() or target_path.stat().st_size < 1024:
        shutil.rmtree(project_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="上傳音檔為空或已損毀。")

    return job_manager.submit_upload_job(
        audio_path=target_path,
        project_id=project_id,
        title=song_title,
        bpm_hint=bpm_hint,
    )


@router.post("/url", response_model=JobState)
async def create_url_job(req: UrlJobRequest) -> JobState:
    try:
        cleaned_url = validate_audio_url(req.url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    hint = (req.title or "").strip() or "link-song"
    project_id = job_manager.allocate_project_id(hint)
    return job_manager.submit_url_job(
        url=cleaned_url,
        project_id=project_id,
        title=req.title,
        bpm_hint=req.bpm_hint,
    )


@router.get("", response_model=list[JobState])
async def list_jobs() -> list[JobState]:
    return job_manager.list_jobs()


@router.get("/{job_id}", response_model=JobState)
async def get_job(job_id: str) -> JobState:
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="找不到指定任務。")
    return job


@router.get("/{job_id}/events")
async def stream_job_events(job_id: str) -> StreamingResponse:
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="找不到指定任務。")

    loop = asyncio.get_running_loop()
    queue = job_manager.subscribe(job_id, loop)

    async def _event_gen():
        try:
            while True:
                try:
                    payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                if payload.get("status") in ("done", "error"):
                    break
        finally:
            job_manager.unsubscribe(job_id, queue)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
