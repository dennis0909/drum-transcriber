"""Song library, score editing, waveform, media streaming & export download APIs."""

from __future__ import annotations

import hashlib
import logging
from contextlib import contextmanager
import json
import math
import re
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import quote

import librosa
import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile, Header, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.api.correction_learning import grid as _bar_voices, strengths, suggest, set_preference
from app.api.job_manager import JobState, get_projects_root, job_manager
from app.api.jobs import ALLOWED_AUDIO_EXTS
from app.pipeline.stems_pack import BAR_PACK_NAME, PACK_NAME, instruments_ready, pack_entries, render_metronome_wav
from app.api.library_store import VALID_SONG_ID_RE, load_library_state, remove_song_from_library
from app.models.score import BarData, ScoreDocument
from app.pipeline.tempo import apply_edits
from app.pipeline.orchestrator import _find_source_audio, re_export_project, re_synth_project, write_score_atomic
from app.pipeline.stage4_audio import is_valid_drum_kit, list_drum_kits, midi_bytes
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
                    "schema": 2,
                    "strengths": strengths(prev),
                    "feel": bar.feel,
                    "ts": round(time.time(), 3),
                    "bar": bar.bar,
                    "start_sec": bar.start_sec,
                    "end_sec": bar.end_sec,
                    "beat_times": bar.beat_times,
                    "pipeline_rev": new.meta.models_used.get("pipeline_rev"),
                    "edition": new.meta.models_used.get("score_edition","single"),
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
def get_song(song_id: str, response: Response) -> ScoreDocument:
    folder = _safe_project_dir(song_id)
    if (folder / ".exports-pending").exists():
        response.headers["X-Export-Status"] = "failed"
    return _tag(response, song_id, _load_score(folder))


def _require_exports(folder: Path) -> None:
    if (folder / ".exports-pending").exists():
        raise HTTPException(409, "譜面已更新，請重試匯出。")


def _version(song_id: str, score: ScoreDocument) -> str:
    payload = json.dumps([song_id, score.model_dump(mode="json")], sort_keys=True)
    return '"' + hashlib.sha256(payload.encode()).hexdigest() + '"'


def _tag(response: Response, song_id: str, score: ScoreDocument) -> ScoreDocument:
    response.headers["ETag"] = _version(song_id, score)
    response.headers["X-Local-Learning"] = "1"
    root = get_projects_root() / song_id / ".score-editions"
    active = score.meta.models_used.get("score_edition")
    if active:
        response.headers["X-Score-Editions"] = ",".join(
            name for name in ("tempo", "nuance", "enhanced", "legacy")
            if name == active or (root / name / "score.json").is_file())
    response.headers["Cache-Control"] = "no-store"
    return score


@contextmanager
def _locked_project(song_id: str, *, require_score: bool = True):
    # macOS/Linux. Lock the directory, since the score inode is replaced.
    import fcntl
    import os

    folder = _safe_project_dir(song_id, require_score)
    fd = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        if song_id in job_manager.active_project_ids():
            raise HTTPException(409, "歌曲有進行中的任務，請稍後重試。")
        yield _safe_project_dir(song_id, require_score)
    finally:
        os.close(fd)


def _check_version(song_id: str, score: ScoreDocument, token: str | None) -> None:
    if not token:
        raise HTTPException(428, "缺少譜面版本，請更新編輯器並重新載入。")
    if token != _version(song_id, score):
        raise HTTPException(412, "譜面版本已變更。請先保留修改，再重新載入比對。")


@router.get("/{song_id}/corrections/{bar_number}")
def correction_suggestions(song_id: str, bar_number: int, response: Response, include_kept: bool = False,
                           if_match: str | None = Header(None)) -> list[dict]:
    with _locked_project(song_id) as folder:
        score = _load_score(folder)
        _check_version(song_id, score, if_match)
        bar = next((b for b in score.bars if b.bar == bar_number), None)
        if not bar:
            raise HTTPException(404, "找不到小節")
        response.headers["Cache-Control"] = "no-store"
        return suggest(folder, score, bar, include_kept=include_kept)


class CorrectionPreference(BaseModel):
    beat: int
    division: int
    slot: int
    add: list[str]
    remove: list[str]
    keep: bool


@router.put("/{song_id}/corrections/{bar_number}/preference")
def correction_preference(song_id: str, bar_number: int, choice: CorrectionPreference,
                          if_match: str | None = Header(None)) -> list[dict]:
    with _locked_project(song_id) as folder:
        score = _load_score(folder)
        _check_version(song_id, score, if_match)
        bar = next((b for b in score.bars if b.bar == bar_number), None)
        if not bar:
            raise HTTPException(404, "找不到小節")
        proposal = choice.model_dump(exclude={"keep"})
        items = suggest(folder, score, bar, include_kept=True)
        item = next((s for s in items if all(s[k] == v for k, v in proposal.items())), None)
        if not item:
            raise HTTPException(409, "這項修譜建議已變更，請重新載入。")
        set_preference(folder, score, bar, item, choice.keep)
        return suggest(folder, score, bar, include_kept=True)


@router.post("/{song_id}/editions/{edition}", response_model=ScoreDocument)
def activate_edition(
    song_id: str, edition: Literal["legacy", "enhanced", "nuance", "tempo"], response: Response,
    if_match: str | None = Header(None),
) -> ScoreDocument:
    """Archive current edits and activate the other score with its own rendered files."""
    with _locked_project(song_id) as folder:
        current = _load_score(folder)
        _check_version(song_id, current, if_match)
        _require_exports(folder)
        active = current.meta.models_used.get("score_edition")
        if active not in ("legacy", "enhanced", "nuance", "tempo"):
            raise HTTPException(409, "這首歌沒有可切換的版本。")
        if active == edition:
            return _tag(response, song_id, current)
        root = folder / ".score-editions"
        source, target = root / active, root / edition
        live = folder / "exports"
        archived, incoming = source / "exports", target / "exports"
        if (any(p.is_symlink() for p in (root, source, target, live, archived,
                                         incoming, target / "score.json"))
                or archived.exists() or not source.is_dir() or not live.is_dir()
                or not (target / "score.json").is_file()):
            raise HTTPException(409, "版本目錄異常，已保留現有鼓譜。")
        other = _load_score(target)
        required = ("drums.mid", "drums_synth.wav", "drum_score.pdf", "drum_score.html",
                    "compare_mix.mp3", "backing_plus_drums.mp3")
        if (other.meta.models_used.get("score_edition") != edition
                or current.meta.source_file != other.meta.source_file
                or current.meta.duration_sec != other.meta.duration_sec
                or any(not (incoming / name).is_file() or (incoming / name).is_symlink()
                       or not (incoming / name).stat().st_size for name in required)):
            raise HTTPException(409, "版本或匯出檔不完整，已保留現有鼓譜。")
        write_score_atomic(source / "score.json", current)
        pending = folder / ".exports-pending"
        pending.touch(exist_ok=False)
        try:
            live.rename(archived)
            incoming.rename(live)
            write_score_atomic(folder / "score.json", other)
        except Exception:
            # If rollback itself fails, leave the marker to block stale exports.
            if archived.exists():
                if live.exists():
                    live.rename(incoming)
                archived.rename(live)
            pending.unlink()
            raise
        pending.unlink()
        return _tag(response, song_id, other)


@router.delete("/{song_id}")
def delete_song(song_id: str) -> dict[str, str]:
    with _locked_project(song_id, require_score=False) as project_dir:
        shutil.rmtree(project_dir)
    remove_song_from_library(song_id)
    return {"deleted": song_id}


@router.put("/{song_id}/score", response_model=ScoreDocument)
def update_song_score(
    song_id: str,
    score: ScoreDocument,
    response: Response,
    reexport: bool = Query(True),
    if_match: str | None = Header(None),
) -> ScoreDocument:
    with _locked_project(song_id) as project_dir:
        current = _load_score(project_dir)
        _check_version(song_id, current, if_match)
        def structure(doc: ScoreDocument):
            return doc.model_dump(exclude={"bars"}), [
                (b.bar, b.start_sec, b.end_sec, b.beat_times) for b in doc.bars
            ]
        if structure(current) != structure(score):
            raise HTTPException(409, "歌曲或小節結構不符，未寫入。")
        try:
            apply_edits(current, score)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        # Record the first known score separately from later manual versions.
        # Older projects may already contain edits, so never label this as raw AI.
        history = project_dir / ".score-history"
        history.mkdir(mode=0o700, exist_ok=True)
        baseline = history / "first-known.json"
        if not baseline.exists():
            write_score_atomic(baseline, current)
        if current != score:
            write_score_atomic(history / f"before-{time.time_ns()}.json", current)
            for old in sorted(history.glob("before-*.json"))[:-20]:
                old.unlink(missing_ok=True)
        pending = project_dir / ".exports-pending"
        pending.touch()
        write_score_atomic(project_dir / "score.json", score)
        response.headers["X-Export-Status"] = "failed"
        try:
            _log_corrections(project_dir, current, score)
        except OSError:
            logging.exception("Correction history unavailable after save")
        if reexport:
            try:
                score = re_export_project(project_dir)
                pending.unlink(missing_ok=True)
                response.headers["X-Export-Status"] = "ready"
            except Exception:
                logging.exception("Export failed after score commit")
                response.headers["X-Export-Status"] = "failed"
                score = _load_score(project_dir)
        return _tag(response, song_id, score)


@router.post("/{song_id}/reexport", response_model=ScoreDocument)
def reexport_song(song_id: str, response: Response, if_match: str | None = Header(None)) -> ScoreDocument:
    with _locked_project(song_id) as folder:
        if if_match is not None:
            _check_version(song_id, _load_score(folder), if_match)
        score = re_export_project(folder)
        (folder / ".exports-pending").unlink(missing_ok=True)
        return _tag(response, song_id, score)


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


@router.get("/{song_id}/instruments")
async def get_song_instruments(song_id: str) -> dict:
    return {"available": instruments_ready(_safe_project_dir(song_id)), "tracks": list(INSTRUMENT_TRACKS)}


@router.post("/{song_id}/instruments", response_model=JobState)
async def separate_song_instruments(song_id: str) -> JobState:
    """Guitar / bass / vocals / piano / other for the mixer (Demucs htdemucs_6s, about 40 s per song)."""
    project_dir = _safe_project_dir(song_id)
    return job_manager.submit_instruments_job(song_id, _load_score(project_dir).meta.title)


def _stem_file_key(name: str) -> str:
    return name.removesuffix(".wav").replace("/", "-")


def _title_for_file(project_dir: Path, song_id: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", _load_score(project_dir).meta.title).strip() or song_id


@router.get("/{song_id}/stems-files")
async def list_stem_files(song_id: str) -> dict:
    """Every WAV of the stem pack as a separate download (the metronome track is rendered on demand)."""
    project_dir = _safe_project_dir(song_id)
    _require_exports(project_dir)
    await run_in_threadpool(render_metronome_wav, project_dir)
    files = [
        {"key": _stem_file_key(name), "name": name, "size": path.stat().st_size}
        for path, name in pack_entries(project_dir)
    ]
    return {"instruments_ready": instruments_ready(project_dir), "files": files}


@router.get("/{song_id}/stems-files/{key}")
async def download_stem_file(song_id: str, key: str) -> FileResponse:
    project_dir = _safe_project_dir(song_id)
    _require_exports(project_dir)
    match = next(((p, n) for p, n in pack_entries(project_dir) if _stem_file_key(n) == key), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"找不到分軌：{key}")
    path, name = match
    dl_name = f"{_title_for_file(project_dir, song_id)}_{name.replace('/', '_')}"
    headers = {"Content-Disposition": f"attachment; filename=\"stem.wav\"; filename*=UTF-8''{quote(dl_name)}"}
    return FileResponse(path=path, media_type="audio/wav", headers=headers)


@router.post("/{song_id}/stems-pack", response_model=JobState)
async def build_song_stems_pack(song_id: str, origin: Literal["song", "bar"] = Query("song")) -> JobState:
    """Zip drums, drum parts, guitar, bass, vocals, piano, other, backing and the transcribed drums as WAV."""
    project_dir = _safe_project_dir(song_id)
    _require_exports(project_dir)
    return job_manager.submit_stems_pack_job(song_id, _load_score(project_dir).meta.title, origin)


@router.delete("/{song_id}/drum-track", response_model=JobState)
async def detach_song_drum_track(song_id: str) -> JobState:
    project_dir = _safe_project_dir(song_id)
    if not (project_dir / "stems_separated" / "drums.wav").exists():
        raise HTTPException(status_code=400, detail="這首歌沒有掛上原始鼓軌。")
    return job_manager.submit_drum_track_job(song_id, _load_score(project_dir).meta.title, None)


@router.post("/{song_id}/kit", response_model=ScoreDocument)
def switch_song_drum_kit(song_id: str, payload: DrumKitUpdateRequest, response: Response, if_match: str | None = Header(None)) -> ScoreDocument:
    if not is_valid_drum_kit(payload.drum_kit):
        raise HTTPException(status_code=400, detail=f"不支援的鼓組音色：{payload.drum_kit}")
    with _locked_project(song_id) as folder:
        if if_match is not None:
            _check_version(song_id, _load_score(folder), if_match)
        _require_exports(folder)
        pending = folder / ".exports-pending"
        pending.touch()
        score = re_synth_project(folder, payload.drum_kit)
        pending.unlink(missing_ok=True)
        return _tag(response, song_id, score)


@router.get("/{song_id}/render-systems")
def get_render_systems(song_id: str, response: Response, layout: Literal["bars", "two", "bar", "half"] = Query("bars")) -> dict:
    project_dir = _safe_project_dir(song_id)
    score = _load_score(project_dir)
    response.headers["X-Score-Version"] = _version(song_id, score)
    response.headers["Cache-Control"] = "no-store"
    return render_score_systems_payload(score, layout)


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


INSTRUMENT_TRACKS = ("guitar", "bass", "vocals", "piano", "other")
CUSTOM_MIX_TRACKS = ("original", "drums", "no_drums", "synth", *INSTRUMENT_TRACKS)
CUSTOM_MIX_KEEP = 4


def _parse_custom_mix(spec: str) -> list[tuple[str, float, float]]:
    """'original:0.78:-0.85,synth:0.95:0.85' -> sorted [(track, gain, pan)], rounded so cache keys repeat."""
    entries: dict[str, tuple[float, float]] = {}
    try:
        for part in spec.split(","):
            name, gain, pan = part.split(":")
            g, p = round(float(gain), 2), round(float(pan), 2)
            if name not in CUSTOM_MIX_TRACKS or not (0.0 <= g <= 2.0 and -1.0 <= p <= 1.0):
                raise ValueError(part)
            entries[name] = (g, p)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"混音參數格式錯誤：{spec}") from exc
    mix = sorted((n, g, p) for n, (g, p) in entries.items())
    return [m for m in mix if m[1] > 0] or mix[:1]


def _stereo_pan_args(gain: float, pan: float) -> str:
    """ffmpeg pan gains reproducing Web Audio's StereoPannerNode on a stereo input, scaled by gain."""
    x = pan + 1.0 if pan <= 0 else pan
    gl, gr = math.cos(x * math.pi / 2), math.sin(x * math.pi / 2)
    ll, lr, rl, rr = (1.0, gl, 0.0, gr) if pan <= 0 else (gl, 0.0, gr, 1.0)
    return f"c0={gain * ll:.4f}*c0+{gain * lr:.4f}*c1|c1={gain * rl:.4f}*c0+{gain * rr:.4f}*c1"


def _ensure_custom_mix_mp3(project_dir: Path, mix: list[tuple[str, float, float]]) -> Path:
    """One stereo file for the custom mixer, so slowed playback can use the browser's pitch-preserving stretch."""
    exports_dir = project_dir / "exports"
    stems_dir = project_dir / "stems"
    paths = {"drums": stems_dir / "drums.wav", "no_drums": stems_dir / "no_drums.wav", "synth": exports_dir / "drums_synth.wav"}
    paths.update({n: stems_dir / "instruments" / f"{n}.wav" for n in INSTRUMENT_TRACKS})
    try:
        inputs = [_find_source_audio(project_dir) if name == "original" else paths[name] for name, _, _ in mix]
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    missing = [p.name for p in inputs if not p.exists()]
    if missing:
        raise HTTPException(status_code=404, detail=f"找不到音軌檔案：{', '.join(missing)}")

    key = hashlib.sha1(",".join(f"{n}:{g}:{p}" for n, g, p in mix).encode()).hexdigest()[:12]
    chains = [
        f"[{i}:a]aformat=sample_rates=44100:channel_layouts=stereo,pan=stereo|{_stereo_pan_args(g, p)}[a{i}]"
        for i, (_, g, p) in enumerate(mix)
    ]
    out = "[a0]"
    if len(mix) > 1:
        chains.append("".join(f"[a{i}]" for i in range(len(mix))) + f"amix=inputs={len(mix)}:normalize=0[out]")
        out = "[out]"

    def build(tmp: Path) -> list[str]:
        args = ["-y", "-hide_banner", "-loglevel", "error"]
        for path in inputs:
            args += ["-i", str(path)]
        return [*args, "-filter_complex", ";".join(chains), "-map", out, "-c:a", "libmp3lame", "-b:a", "160k", str(tmp)]

    path = _transcode_mp3_if_stale(inputs, exports_dir / f"mix_{key}.mp3", build)
    renders = [f for f in exports_dir.glob("mix_*.mp3") if ".tmp." not in f.name]
    for old in sorted(renders, key=lambda f: f.stat().st_mtime, reverse=True)[CUSTOM_MIX_KEEP:]:
        if old != path:
            old.unlink(missing_ok=True)
    return path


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
        "custom_mix",
        "guitar",
        "bass",
        "vocals",
        "piano",
        "other",
    ],
    mix: Optional[str] = Query(None),
) -> FileResponse:
    project_dir = _safe_project_dir(song_id)
    if track in {"synth", "compare_mix", "drums_ab", "backing_plus_drums", "custom_mix"}:
        _require_exports(project_dir)
    exports_dir = project_dir / "exports"
    stems_dir = project_dir / "stems"
    headers: dict[str, str] = {}

    if track == "custom_mix":
        if not mix:
            raise HTTPException(status_code=400, detail="缺少混音參數。")
        path = await run_in_threadpool(_ensure_custom_mix_mp3, project_dir, _parse_custom_mix(mix))
        headers["Cache-Control"] = "no-cache"
    elif track == "compare_mix":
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
    elif track in INSTRUMENT_TRACKS:
        inst_wav = stems_dir / "instruments" / f"{track}.wav"
        if not inst_wav.exists():
            raise HTTPException(status_code=404, detail="這首歌還沒分離樂器。")
        path = await run_in_threadpool(_ensure_stream_mp3, inst_wav, exports_dir / f"stream_{track}.mp3", "160k")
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
    kind: Literal["pdf", "midi", "compare_mp3", "backing_plus_mp3", "html", "stems_pack"],
    download: int = Query(0),
    origin: Literal["song", "bar"] = Query("song"),
) -> Response:
    project_dir = _safe_project_dir(song_id)
    _require_exports(project_dir)
    score = _load_score(project_dir)
    title_clean = re.sub(r'[\\/:*?"<>|]+', "_", score.meta.title).strip() or song_id

    if kind == "midi":
        # Older libraries may have only bar-relative exports. Never serve
        # one of those labelled as song-relative or modify an existing file.
        content = await run_in_threadpool(midi_bytes, score, origin)
        headers = {"Cache-Control": "no-store"}
        if download:
            name = quote(f"{title_clean}_{origin}.mid", safe="")
            headers["Content-Disposition"] = f"attachment; filename=drums-{origin}.mid; filename*=UTF-8''{name}"
        return Response(content, media_type="audio/midi", headers=headers)
    mapping = {
        "pdf": ("drum_score.pdf", "application/pdf", f"{title_clean}_爵士鼓譜.pdf"),
        "compare_mp3": ("compare_mix.mp3", "audio/mpeg", f"{title_clean}_左原曲右採譜.mp3"),
        "backing_plus_mp3": ("backing_plus_drums.mp3", "audio/mpeg", f"{title_clean}_無鼓伴奏加採譜鼓.mp3"),
        "html": ("drum_score.html", "text/html", f"{title_clean}_鼓譜.html"),
        "stems_pack": (BAR_PACK_NAME if origin == "bar" else PACK_NAME, "application/zip", f"{title_clean}_WAV分軌_{origin}.zip"),
    }
    filename, media_type, dl_name = mapping[kind]
    path = project_dir / "exports" / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"找不到匯出檔案：{filename}")

    if kind == "stems_pack":
        sources = [project_dir / "score.json", *(p for p, _ in pack_entries(project_dir))]
        if any(p.stat().st_mtime_ns > path.stat().st_mtime_ns for p in sources):
            raise HTTPException(409, "分軌或譜面已更新，請重新打包。")

    headers: dict[str, str] = {}
    if download:
        ascii_fallback = f"drum_export{path.suffix}"
        encoded = quote(dl_name)
        headers["Content-Disposition"] = f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{encoded}"

    return FileResponse(path=path, media_type=media_type, headers=headers)
