"""Song library, score editing, waveform, media streaming & export download APIs."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import librosa
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.job_manager import JobState, get_projects_root, job_manager
from app.api.jobs import ALLOWED_AUDIO_EXTS
from app.api.library_store import VALID_SONG_ID_RE, load_library_state, remove_song_from_library
from app.models.score import BarData, ScoreDocument
from app.pipeline.orchestrator import _find_source_audio, re_export_project, re_synth_project
from app.pipeline.stage4_audio import is_valid_drum_kit, list_drum_kits
from app.pipeline.stage5_pdf import render_score_systems_payload

router = APIRouter(prefix="/songs", tags=["songs"])

SONG_ID_RE = VALID_SONG_ID_RE


class SongSummary(BaseModel):
    id: str
    title: str
    duration_sec: float
    primary_bpm: float
    double_time_bpm: float
    time_signature: str
    total_bars: int
    active_drum_bars: int
    sections_count: int
    has_pdf: bool
    updated_at: float


class DrumKitUpdateRequest(BaseModel):
    drum_kit: str


def _safe_project_dir(song_id: str, require_score: bool = True) -> Path:
    if not SONG_ID_RE.fullmatch(song_id):
        raise HTTPException(status_code=400, detail="無效的歌曲 ID。")
    root = get_projects_root().resolve()
    project_dir = (root / song_id).resolve()
    if project_dir.parent != root or not project_dir.exists() or not project_dir.is_dir():
        raise HTTPException(status_code=404, detail="找不到指定歌曲專案。")
    if require_score and not (project_dir / "score.json").exists():
        raise HTTPException(status_code=404, detail="歌曲尚未完成鼓譜分析。")
    return project_dir


def _load_score(project_dir: Path) -> ScoreDocument:
    score_path = project_dir / "score.json"
    return ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8"))


def _bar_voices(bar: BarData) -> dict:
    return {
        "is_tacet": bar.is_tacet,
        "grid_16": [[e.v for e in slot] for slot in bar.grid_16],
        "tuplets": [
            {"beat": tg.beat, "division": tg.division, "hits": [[e.v for e in slot] for slot in tg.hits]}
            for tg in bar.tuplets
        ],
    }


def _log_corrections(project_dir: Path, old: ScoreDocument, new: ScoreDocument) -> int:
    """Append user-edited bars (before/after voices) to corrections.jsonl as ground truth for evaluation."""
    old_by_bar = {b.bar: b for b in old.bars}
    rows = []
    for bar in new.bars:
        prev = old_by_bar.get(bar.bar)
        if prev is None:
            continue
        before, after = _bar_voices(prev), _bar_voices(bar)
        if before != after:
            rows.append(
                {
                    "ts": round(time.time(), 3),
                    "bar": bar.bar,
                    "start_sec": bar.start_sec,
                    "end_sec": bar.end_sec,
                    "beat_times": bar.beat_times,
                    "pipeline_rev": new.meta.models_used.get("pipeline_rev"),
                    "before": before,
                    "after": after,
                }
            )
    if rows:
        with (project_dir / "corrections.jsonl").open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


@router.get("", response_model=list[SongSummary])
async def list_songs() -> list[SongSummary]:
    root = get_projects_root()
    items: list[SongSummary] = []
    for sub in root.iterdir():
        if not sub.is_dir() or not SONG_ID_RE.fullmatch(sub.name):
            continue
        score_path = sub / "score.json"
        if not score_path.exists():
            continue
        try:
            score = _load_score(sub)
        except Exception:
            continue
        pdf_exists = (sub / "exports" / "drum_score.pdf").exists()
        items.append(
            SongSummary(
                id=sub.name,
                title=score.meta.title,
                duration_sec=score.meta.duration_sec,
                primary_bpm=score.meta.primary_bpm,
                double_time_bpm=score.meta.double_time_bpm,
                time_signature=score.meta.time_signature,
                total_bars=score.meta.total_bars,
                active_drum_bars=score.meta.active_drum_bars,
                sections_count=len(score.sections),
                has_pdf=pdf_exists,
                updated_at=score_path.stat().st_mtime,
            )
        )
    state = load_library_state(prune=False)
    order_rank = {sid: idx for idx, sid in enumerate(state.song_order)}
    # Newly added songs not yet ordered appear first by newest updated_at, followed by saved order.
    items.sort(key=lambda x: (0, -x.updated_at) if x.id not in order_rank else (1, order_rank[x.id]))
    return items


@router.get("/drum-kits")
async def get_drum_kits() -> list[dict[str, str]]:
    return list_drum_kits()


@router.get("/{song_id}", response_model=ScoreDocument)
async def get_song(song_id: str) -> ScoreDocument:
    project_dir = _safe_project_dir(song_id)
    return _load_score(project_dir)


@router.delete("/{song_id}")
async def delete_song(song_id: str) -> dict[str, str]:
    project_dir = _safe_project_dir(song_id, require_score=False)
    shutil.rmtree(project_dir)
    remove_song_from_library(song_id)
    return {"deleted": song_id}


@router.put("/{song_id}/score", response_model=ScoreDocument)
async def update_song_score(
    song_id: str,
    score: ScoreDocument,
    reexport: bool = Query(True),
) -> ScoreDocument:
    project_dir = _safe_project_dir(song_id)
    score_path = project_dir / "score.json"
    _log_corrections(project_dir, _load_score(project_dir), score)
    score_path.write_text(score.model_dump_json(indent=2), encoding="utf-8")
    if reexport:
        updated = await run_in_threadpool(re_export_project, project_dir)
        return updated
    return score


@router.post("/{song_id}/reexport", response_model=ScoreDocument)
async def reexport_song(song_id: str) -> ScoreDocument:
    project_dir = _safe_project_dir(song_id)
    return await run_in_threadpool(re_export_project, project_dir)


@router.post("/{song_id}/drum-track", response_model=JobState)
async def attach_song_drum_track(song_id: str, file: UploadFile = File(...)) -> JobState:
    """Re-transcribe from the song's original drum recording (aligned to the mix automatically)."""
    project_dir = _safe_project_dir(song_id)
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTS:
        raise HTTPException(status_code=400, detail=f"不支援的音檔格式：{ext or '未知'}")
    upload = project_dir / f"_upload_drum_track_{uuid.uuid4().hex[:8]}{ext}"
    with upload.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    return job_manager.submit_drum_track_job(song_id, _load_score(project_dir).meta.title, upload)


@router.delete("/{song_id}/drum-track", response_model=JobState)
async def detach_song_drum_track(song_id: str) -> JobState:
    project_dir = _safe_project_dir(song_id)
    if not (project_dir / "stems_separated" / "drums.wav").exists():
        raise HTTPException(status_code=400, detail="這首歌沒有掛上原始鼓軌。")
    return job_manager.submit_drum_track_job(song_id, _load_score(project_dir).meta.title, None)


@router.post("/{song_id}/kit", response_model=ScoreDocument)
async def switch_song_drum_kit(song_id: str, payload: DrumKitUpdateRequest) -> ScoreDocument:
    if not is_valid_drum_kit(payload.drum_kit):
        raise HTTPException(status_code=400, detail=f"不支援的鼓組音色：{payload.drum_kit}")
    project_dir = _safe_project_dir(song_id)
    return await run_in_threadpool(re_synth_project, project_dir, payload.drum_kit)


@router.get("/{song_id}/render-systems")
async def get_render_systems(song_id: str) -> dict:
    project_dir = _safe_project_dir(song_id)
    score = _load_score(project_dir)
    return render_score_systems_payload(score)


def _compute_waveform(source_audio: Path, cache_path: Path, buckets: int = 800) -> dict:
    if cache_path.exists():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(data.get("peaks"), list) and len(data["peaks"]) == buckets:
                return data
        except Exception:
            pass

    y, sr = librosa.load(str(source_audio), sr=22050, mono=True)
    duration_sec = float(len(y) / sr) if sr > 0 else 0.0
    if len(y) == 0:
        peaks = [0.0] * buckets
    else:
        chunks = np.array_split(np.abs(y), buckets)
        raw_peaks = np.array([float(np.max(c)) if len(c) else 0.0 for c in chunks], dtype=np.float32)
        max_pk = float(np.max(raw_peaks))
        if max_pk > 1e-6:
            raw_peaks = raw_peaks / max_pk
        peaks = [round(float(x), 4) for x in raw_peaks]

    payload = {"duration_sec": round(duration_sec, 3), "peaks": peaks}
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


@router.get("/{song_id}/waveform")
async def get_waveform(song_id: str) -> dict:
    project_dir = _safe_project_dir(song_id)
    try:
        src = _find_source_audio(project_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return await run_in_threadpool(_compute_waveform, src, project_dir / "waveform.json")


_TRANSCODE_LOCKS_GUARD = threading.Lock()
_TRANSCODE_LOCKS: dict[Path, threading.Lock] = {}


def _get_transcode_lock(dst: Path) -> threading.Lock:
    resolved = dst.resolve()
    with _TRANSCODE_LOCKS_GUARD:
        lock = _TRANSCODE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _TRANSCODE_LOCKS[resolved] = lock
        return lock


def _transcode_mp3_if_stale(inputs: list[Path], dst_mp3: Path, build_cmd) -> Path:
    """Thread-safely transcode audio inputs to dst_mp3 using an atomic temp rename."""
    newest_src_mtime = max(p.stat().st_mtime for p in inputs)
    if dst_mp3.exists() and dst_mp3.stat().st_mtime >= newest_src_mtime:
        return dst_mp3

    lock = _get_transcode_lock(dst_mp3)
    with lock:
        newest_src_mtime = max(p.stat().st_mtime for p in inputs)
        if dst_mp3.exists() and dst_mp3.stat().st_mtime >= newest_src_mtime:
            return dst_mp3

        dst_mp3.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        tmp_mp3 = dst_mp3.with_name(f"{dst_mp3.stem}.{uuid.uuid4().hex[:8]}.tmp.mp3")
        cmd = [ffmpeg_bin, *build_cmd(tmp_mp3)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{proc.stderr}")
            tmp_mp3.replace(dst_mp3)
        except Exception:
            if tmp_mp3.exists():
                tmp_mp3.unlink()
            raise
    return dst_mp3


def _ensure_stream_mp3(src_audio: Path, dst_mp3: Path, bitrate: str = "160k") -> Path:
    return _transcode_mp3_if_stale(
        [src_audio],
        dst_mp3,
        lambda tmp: [
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_audio),
            "-c:a",
            "libmp3lame",
            "-b:a",
            bitrate,
            str(tmp),
        ],
    )


def _ensure_drums_ab_mp3(drums_wav: Path, synth_wav: Path, dst_mp3: Path) -> Path:
    return _transcode_mp3_if_stale(
        [drums_wav, synth_wav],
        dst_mp3,
        lambda tmp: [
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(drums_wav),
            "-i",
            str(synth_wav),
            "-filter_complex",
            "[0:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1,volume=-1dB[l];"
            "[1:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1[r];"
            "[l][r]join=inputs=2:channel_layout=stereo[out]",
            "-map",
            "[out]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(tmp),
        ],
    )


@router.get("/{song_id}/media/{track}")
async def stream_media_track(
    song_id: str,
    track: Literal[
        "original",
        "drums",
        "no_drums",
        "synth",
        "compare_mix",
        "drums_ab",
        "backing_plus_drums",
    ],
) -> FileResponse:
    project_dir = _safe_project_dir(song_id)
    exports_dir = project_dir / "exports"
    stems_dir = project_dir / "stems"
    headers: dict[str, str] = {}

    if track == "compare_mix":
        path = exports_dir / "compare_mix.mp3"
        headers["Cache-Control"] = "no-cache"
    elif track == "backing_plus_drums":
        path = exports_dir / "backing_plus_drums.mp3"
        headers["Cache-Control"] = "no-cache"
    elif track == "drums_ab":
        drums_wav = stems_dir / "drums.wav"
        synth_wav = exports_dir / "drums_synth.wav"
        if not drums_wav.exists() or not synth_wav.exists():
            raise HTTPException(status_code=404, detail="找不到純鼓或採譜鼓音軌檔案。")
        path = await run_in_threadpool(_ensure_drums_ab_mp3, drums_wav, synth_wav, exports_dir / "drums_ab.mp3")
        headers["Cache-Control"] = "no-cache"
    elif track == "original":
        try:
            src = _find_source_audio(project_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if src.suffix.lower() == ".mp3":
            path = src
        else:
            path = await run_in_threadpool(_ensure_stream_mp3, src, exports_dir / "stream_original.mp3", "192k")
    elif track == "drums":
        drums_wav = stems_dir / "drums.wav"
        if not drums_wav.exists():
            raise HTTPException(status_code=404, detail="找不到純鼓音軌檔案。")
        path = await run_in_threadpool(_ensure_stream_mp3, drums_wav, exports_dir / "stream_drums.mp3", "160k")
    elif track == "no_drums":
        no_drums_wav = stems_dir / "no_drums.wav"
        if not no_drums_wav.exists():
            raise HTTPException(status_code=404, detail="找不到無鼓伴奏音軌檔案。")
        path = await run_in_threadpool(_ensure_stream_mp3, no_drums_wav, exports_dir / "stream_no_drums.mp3", "160k")
    else:  # synth
        synth_wav = exports_dir / "drums_synth.wav"
        if not synth_wav.exists():
            raise HTTPException(status_code=404, detail="找不到採譜鼓音軌檔案。")
        path = await run_in_threadpool(_ensure_stream_mp3, synth_wav, exports_dir / "stream_synth.mp3", "160k")
        headers["Cache-Control"] = "no-cache"

    if not path.exists():
        raise HTTPException(status_code=404, detail=f"找不到音軌檔案：{track}")

    return FileResponse(path=path, media_type="audio/mpeg", headers=headers)


@router.get("/{song_id}/exports/{kind}")
async def download_export(
    song_id: str,
    kind: Literal["pdf", "midi", "compare_mp3", "backing_plus_mp3", "html"],
    download: int = Query(0),
) -> FileResponse:
    project_dir = _safe_project_dir(song_id)
    score = _load_score(project_dir)
    title_clean = re.sub(r'[\\/:*?"<>|]+', "_", score.meta.title).strip() or song_id

    mapping = {
        "pdf": ("drum_score.pdf", "application/pdf", f"{title_clean}_爵士鼓譜.pdf"),
        "midi": ("drums.mid", "audio/midi", f"{title_clean}_鼓組.mid"),
        "compare_mp3": ("compare_mix.mp3", "audio/mpeg", f"{title_clean}_左原曲右採譜.mp3"),
        "backing_plus_mp3": ("backing_plus_drums.mp3", "audio/mpeg", f"{title_clean}_無鼓伴奏加採譜鼓.mp3"),
        "html": ("drum_score.html", "text/html", f"{title_clean}_鼓譜.html"),
    }
    filename, media_type, dl_name = mapping[kind]
    path = project_dir / "exports" / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"找不到匯出檔案：{filename}")

    headers: dict[str, str] = {}
    if download:
        ascii_fallback = f"drum_export{path.suffix}"
        encoded = quote(dl_name)
        headers["Content-Disposition"] = f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}"

    return FileResponse(path=path, media_type=media_type, headers=headers)
