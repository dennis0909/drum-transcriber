"""Serialized background job registry and SSE event publisher."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel

from app.pipeline.drum_track import attach_drum_track, detach_drum_track
from app.pipeline.stems_pack import build_stems_pack, separate_instruments
from app.pipeline.orchestrator import (
    DATA_PROJECTS_DIR,
    MODEL_CACHE_DIR,
    _find_source_audio,
    _slugify_project_id,
    run_full_pipeline,
)
from app.pipeline.stage0_ingest import ingest_audio_url

logger = logging.getLogger(__name__)


def get_projects_root() -> Path:
    override = os.environ.get("DRUM_PROJECTS_DIR")
    root = Path(override) if override else DATA_PROJECTS_DIR
    root.mkdir(parents=True, exist_ok=True)
    return root


class JobState(BaseModel):
    job_id: str
    project_id: str
    title: str
    source_type: Literal["upload", "url", "drum_track", "stems_pack", "instruments"]
    status: Literal["queued", "running", "done", "error"]
    stage: int
    total_stages: int
    progress: float
    message: str
    error: Optional[str] = None
    created_at: float
    updated_at: float


def _overall_progress(stage: int, frac: float, has_stage0: bool) -> float:
    frac = max(0.0, min(1.0, float(frac)))
    if has_stage0:
        weights = {
            0: (0.00, 0.12),
            1: (0.12, 0.62),
            2: (0.62, 0.76),
            3: (0.76, 0.88),
            4: (0.88, 0.95),
            5: (0.95, 1.00),
        }
    else:
        weights = {
            1: (0.00, 0.56),
            2: (0.56, 0.72),
            3: (0.72, 0.86),
            4: (0.86, 0.95),
            5: (0.95, 1.00),
        }
    lo, hi = weights.get(stage, (0.0, 1.0))
    return round(lo + (hi - lo) * frac, 4)


class JobManager:
    """Manages serialized background analysis jobs and SSE subscribers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}
        # Strictly 1 worker so two Demucs/DrumSep jobs never compete for 16 GB MPS RAM
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drum-worker")

    def allocate_project_id(self, hint: str) -> str:
        root = get_projects_root()
        base = _slugify_project_id(hint)
        cand = base
        if (root / cand).exists():
            cand = f"{base}-{uuid.uuid4().hex[:6]}"
        return cand

    def list_jobs(self) -> list[JobState]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get_job(self, job_id: str) -> Optional[JobState]:
        with self._lock:
            j = self._jobs.get(job_id)
            return j.model_copy() if j else None

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, q))
            cur = self._jobs.get(job_id)
            if cur is not None:
                q.put_nowait(cur.model_dump())
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [(lp, qq) for lp, qq in subs if qq is not q]

    def _update(self, job_id: str, **kwargs: object) -> None:
        with self._lock:
            cur = self._jobs[job_id]
            updated = cur.model_copy(update={**kwargs, "updated_at": time.time()})
            self._jobs[job_id] = updated
            payload = updated.model_dump()
            subs = list(self._subscribers.get(job_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, payload)
            except RuntimeError:
                pass

    def submit_upload_job(
        self,
        audio_path: Path,
        project_id: str,
        title: str,
        bpm_hint: str = "auto",
    ) -> JobState:
        now = time.time()
        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            job_id=job_id,
            project_id=project_id,
            title=title,
            source_type="upload",
            status="queued",
            stage=1,
            total_stages=5,
            progress=0.0,
            message="已加入排程，準備執行 AI 鼓譜分析...",
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_upload_worker, job_id, audio_path, project_id, title, bpm_hint)
        return job

    def submit_url_job(
        self,
        url: str,
        project_id: str,
        title: Optional[str],
        bpm_hint: str = "auto",
    ) -> JobState:
        now = time.time()
        job_id = uuid.uuid4().hex[:12]
        display_title = (title or "").strip() or "從連結擷取中..."
        job = JobState(
            job_id=job_id,
            project_id=project_id,
            title=display_title,
            source_type="url",
            status="queued",
            stage=0,
            total_stages=6,
            progress=0.0,
            message="已加入排程，準備從連結下載音軌...",
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_url_worker, job_id, url, project_id, title, bpm_hint)
        return job

    def submit_drum_track_job(self, project_id: str, title: str, drum_track: Optional[Path]) -> JobState:
        """Re-transcribe an existing song from an uploaded drum track (or revert when ``drum_track`` is None)."""
        now = time.time()
        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            job_id=job_id,
            project_id=project_id,
            title=title,
            source_type="drum_track",
            status="queued",
            stage=1,
            total_stages=5,
            progress=0.0,
            message="已加入排程：用原始鼓軌重新採譜..." if drum_track else "已加入排程：改回 AI 分軌採譜...",
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_drum_track_worker, job_id, project_id, drum_track)
        return job

    def submit_instruments_job(self, project_id: str, title: str) -> JobState:
        """Separate guitar/bass/vocals/piano/other for the mixer."""
        now = time.time()
        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            job_id=job_id, project_id=project_id, title=title, source_type="instruments", status="queued",
            stage=1, total_stages=1, progress=0.0, message="已加入排程：分離樂器...", created_at=now, updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_instruments_worker, job_id, project_id)
        return job

    def _run_instruments_worker(self, job_id: str, project_id: str) -> None:
        self._update(job_id, status="running", progress=0.1, message="正在用 htdemucs_6s 分離吉他、貝斯、人聲、鋼琴...")
        try:
            separate_instruments(get_projects_root() / project_id, MODEL_CACHE_DIR)
            self._update(job_id, status="done", progress=1.0, message="樂器分離完成，混音台已加入吉他、貝斯、人聲、鋼琴、其他")
        except Exception as exc:
            logger.exception("Instruments job %s failed", job_id)
            self._update(job_id, status="error", error=str(exc), message=f"分離失敗：{exc}")

    def submit_stems_pack_job(self, project_id: str, title: str) -> JobState:
        """Separate guitar/bass/vocals/piano (once) and zip all stems for download."""
        now = time.time()
        job_id = uuid.uuid4().hex[:12]
        job = JobState(
            job_id=job_id,
            project_id=project_id,
            title=title,
            source_type="stems_pack",
            status="queued",
            stage=1,
            total_stages=1,
            progress=0.0,
            message="已加入排程：WAV 分軌包...",
            created_at=now,
            updated_at=now,
        )
        with self._lock:
            self._jobs[job_id] = job
        self._executor.submit(self._run_stems_pack_worker, job_id, project_id, title)
        return job

    def _run_stems_pack_worker(self, job_id: str, project_id: str, title: str) -> None:
        self._update(job_id, status="running", stage=1, progress=0.02, message="開始準備 WAV 分軌包...")
        try:
            build_stems_pack(
                get_projects_root() / project_id,
                MODEL_CACHE_DIR,
                title,
                progress_cb=lambda msg, frac: self._update(job_id, progress=frac, message=msg),
            )
            self._update(job_id, status="done", progress=1.0, message="WAV 分軌包已完成")
        except Exception as exc:
            logger.exception("Stems-pack job %s failed", job_id)
            self._update(job_id, status="error", error=str(exc), message=f"打包失敗：{exc}")

    def _run_drum_track_worker(self, job_id: str, project_id: str, drum_track: Optional[Path]) -> None:
        projects_root = get_projects_root()
        project_dir = projects_root / project_id
        self._update(job_id, status="running", stage=1, progress=0.02, message="開始處理鼓軌...")
        try:
            def _cb(stage: int, msg: str, frac: float) -> None:
                self._update(job_id, stage=stage, progress=_overall_progress(stage, frac, has_stage0=False), message=msg)

            if drum_track is not None:
                attach_drum_track(project_dir, drum_track, MODEL_CACHE_DIR, progress_cb=lambda msg, frac: _cb(1, msg, frac))
            else:
                detach_drum_track(project_dir)
            score_path = project_dir / "score.json"
            backup_dir = project_dir / "backups"
            backup_dir.mkdir(exist_ok=True)
            shutil.copy2(score_path, backup_dir / f"score-{time.strftime('%Y%m%d-%H%M%S')}-before-drum-track.json")
            meta = json.loads(score_path.read_text(encoding="utf-8"))["meta"]
            run_full_pipeline(
                audio_path=_find_source_audio(project_dir),
                title=meta["title"],
                project_id=project_id,
                projects_root=projects_root,
                model_cache_dir=MODEL_CACHE_DIR,
                progress_cb=_cb,
                drum_kit=meta.get("drum_kit"),
            )
            done_msg = "已用原始鼓軌完成重新採譜" if drum_track is not None else "已改回 AI 分軌採譜"
            self._update(job_id, status="done", stage=5, progress=1.0, message=done_msg)
        except Exception as exc:
            logger.exception("Drum-track job %s failed", job_id)
            self._update(job_id, status="error", error=str(exc), message=f"處理失敗：{exc}")
        finally:
            if drum_track is not None:
                drum_track.unlink(missing_ok=True)

    def _run_upload_worker(
        self,
        job_id: str,
        audio_path: Path,
        project_id: str,
        title: str,
        bpm_hint: str,
    ) -> None:
        projects_root = get_projects_root()
        self._update(job_id, status="running", stage=1, progress=0.02, message="開始處理音檔...")
        try:
            def _cb(stage: int, msg: str, frac: float) -> None:
                self._update(
                    job_id,
                    stage=stage,
                    progress=_overall_progress(stage, frac, has_stage0=False),
                    message=msg,
                )

            run_full_pipeline(
                audio_path=audio_path,
                title=title,
                project_id=project_id,
                bpm_hint=bpm_hint,
                projects_root=projects_root,
                model_cache_dir=MODEL_CACHE_DIR,
                progress_cb=_cb,
            )
            self._update(job_id, status="done", stage=5, progress=1.0, message="分析完成！已產出 PDF、MIDI 與對照試聽檔")
        except Exception as exc:
            logger.exception("Upload job %s failed", job_id)
            self._update(job_id, status="error", error=str(exc), message=f"分析失敗：{exc}")

    def _run_url_worker(
        self,
        job_id: str,
        url: str,
        project_id: str,
        title: Optional[str],
        bpm_hint: str,
    ) -> None:
        projects_root = get_projects_root()
        project_dir = projects_root / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        self._update(job_id, status="running", stage=0, progress=0.02, message="正在從連結擷取音訊...")
        try:
            def _cb0(msg: str, frac: float) -> None:
                self._update(
                    job_id,
                    stage=0,
                    progress=_overall_progress(0, frac, has_stage0=True),
                    message=msg,
                )

            audio_path, resolved_title = ingest_audio_url(
                url=url,
                target_dir=project_dir,
                title_override=title,
                progress_cb=_cb0,
            )
            self._update(job_id, title=resolved_title)

            def _cb(stage: int, msg: str, frac: float) -> None:
                self._update(
                    job_id,
                    stage=stage,
                    progress=_overall_progress(stage, frac, has_stage0=True),
                    message=msg,
                )

            run_full_pipeline(
                audio_path=audio_path,
                title=resolved_title,
                project_id=project_id,
                bpm_hint=bpm_hint,
                projects_root=projects_root,
                model_cache_dir=MODEL_CACHE_DIR,
                progress_cb=_cb,
            )
            self._update(job_id, status="done", stage=5, progress=1.0, message="分析完成！已產出 PDF、MIDI 與對照試聽檔")
        except Exception as exc:
            logger.exception("URL job %s failed", job_id)
            self._update(job_id, status="error", error=str(exc), message=f"處理失敗：{exc}")


job_manager = JobManager()
