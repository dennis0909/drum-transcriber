"""Upload, URL ingestion, and SSE progress endpoints."""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.api.ingest_guard import (
    canonical_url as canonical_key,
    find_duplicate_audio,
    find_duplicate_url,
    find_orphans,
    project_source_sha1,
    write_source_url,
)
from app.api.job_manager import JobState, get_projects_root, job_manager
from app.pipeline.stage0_ingest import validate_audio_url

router = APIRouter(prefix="/jobs", tags=["jobs"])

ALLOWED_AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac"}


class UrlJobRequest(BaseModel):
    url: str
    title: Optional[str] = None
    bpm_hint: Literal["auto", "1x", "2x"] = "auto"


class RejectedItem(BaseModel):
    name: str
    reason: str
    existing_project_id: Optional[str] = None


class BatchResponse(BaseModel):
    batch_id: str
    accepted: list[JobState]
    rejected: list[RejectedItem]


def _json_param(raw: str, kind: type, label: str) -> Any:
    if not raw.strip():
        return kind()
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"{label} 不是有效的 JSON。") from exc
    if not isinstance(value, kind):
        raise HTTPException(status_code=400, detail=f"{label} 格式錯誤。")
    return value


def _process_batch(
    files: list[tuple[str, BinaryIO]],
    url_lines: list[str],
    bpm_hint: str,
    allow_duplicates: bool,
    file_titles: list[Any],
    url_titles: dict[str, Any],
) -> BatchResponse:
    """Accept what is valid; every bad item is reported in `rejected` and never fails the batch."""
    root = get_projects_root()
    batch_id = uuid.uuid4().hex[:8]
    accepted: list[JobState] = []
    rejected: list[RejectedItem] = []

    for i, (filename, fobj) in enumerate(files):
        name = filename or f"file-{i + 1}"
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTS:
            rejected.append(RejectedItem(name=name, reason=f"不支援的音檔格式 ({ext or '無副檔名'})，請上傳 MP3 / WAV / M4A / FLAC / OGG。"))
            continue
        given = file_titles[i] if i < len(file_titles) and isinstance(file_titles[i], str) else ""
        title = given.strip() or Path(name).stem or "未命名曲目"
        project_id = job_manager.reserve_project_id(title)
        project_dir = root / project_id
        target = project_dir / f"source{ext}"
        try:
            with target.open("wb") as out:
                shutil.copyfileobj(fobj, out)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(project_dir, ignore_errors=True)
            rejected.append(RejectedItem(name=name, reason=f"寫入失敗：{exc}"))
            continue
        if target.stat().st_size < 1024:
            shutil.rmtree(project_dir, ignore_errors=True)
            rejected.append(RejectedItem(name=name, reason="上傳音檔為空或已損毀。"))
            continue
        if not allow_duplicates:
            dup = find_duplicate_audio(root, project_source_sha1(project_dir) or "", job_manager.active_project_ids(), exclude=project_id)
            if dup:
                shutil.rmtree(project_dir, ignore_errors=True)
                rejected.append(RejectedItem(name=name, reason=f"與現有歌曲「{dup}」的音檔相同。", existing_project_id=dup))
                continue
        accepted.append(job_manager.submit_upload_job(target, project_id, title, bpm_hint, batch_id))

    seen_urls: set[str] = set()
    for line in url_lines:
        raw = line.strip()
        if not raw:
            continue
        try:
            cleaned = validate_audio_url(raw)
        except ValueError as exc:
            rejected.append(RejectedItem(name=raw, reason=str(exc)))
            continue
        key = canonical_key(cleaned)
        if key in seen_urls:
            rejected.append(RejectedItem(name=raw, reason="同一批次內重複的連結。"))
            continue
        seen_urls.add(key)
        if not allow_duplicates:
            dup = find_duplicate_url(root, cleaned, job_manager.active_project_ids())
            if dup:
                rejected.append(RejectedItem(name=raw, reason=f"此連結已匯入為歌曲「{dup}」。", existing_project_id=dup))
                continue
        given = url_titles.get(raw)
        title = given.strip() if isinstance(given, str) and given.strip() else None
        project_id = job_manager.reserve_project_id(title or "link-song")
        write_source_url(root / project_id, cleaned)
        accepted.append(job_manager.submit_url_job(cleaned, project_id, title, bpm_hint, batch_id))

    return BatchResponse(batch_id=batch_id, accepted=accepted, rejected=rejected)


@router.post("/batch", response_model=BatchResponse)
async def create_batch_jobs(
    files: list[UploadFile] = File(default=[]),
    urls: str = Form(""),
    bpm_hint: Literal["auto", "1x", "2x"] = Form("auto"),
    allow_duplicates: bool = Form(False),
    file_titles: str = Form(""),
    url_titles: str = Form(""),
) -> BatchResponse:
    """Many files and/or URLs (one per line) at once; each becomes one job in the serialized queue."""
    url_lines = urls.splitlines()
    if not files and not any(l.strip() for l in url_lines):
        raise HTTPException(status_code=400, detail="請至少提供一個音檔或連結。")
    titles = _json_param(file_titles, list, "file_titles")
    utitles = _json_param(url_titles, dict, "url_titles")
    try:
        return await run_in_threadpool(
            _process_batch, [(f.filename or "", f.file) for f in files], url_lines, bpm_hint, allow_duplicates, titles, utitles
        )
    finally:
        for f in files:
            await f.close()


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
async def list_jobs(batch_id: Optional[str] = Query(None)) -> list[JobState]:
    return job_manager.list_jobs(batch_id)


# Static paths must stay above /{job_id}.
@router.get("/orphans")
async def list_orphan_projects() -> dict:
    """Project dirs with a source file but no score.json and no queued/running job (e.g. after a crash). Never deleted."""
    return {"orphan_projects": find_orphans(get_projects_root(), job_manager.active_project_ids())}


@router.get("/{job_id}", response_model=JobState)
async def get_job(job_id: str) -> JobState:
    job = job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="找不到指定任務。")
    return job


@router.post("/{job_id}/cancel", response_model=JobState)
async def cancel_job(job_id: str) -> JobState:
    try:
        return job_manager.cancel_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="找不到指定任務。") from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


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
