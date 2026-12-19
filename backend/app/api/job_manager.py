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
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Literal, Optional

from pydantic import BaseModel

from app.api.heavy_lock import HeavyWorkLock, lock_path_for
from app.api.job_store import load_records, save_records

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
from app.storage import StorageUnavailable, check_path, check_storage

logger = logging.getLogger(__name__)


def storage_ready() -> Path:
    override = os.environ.get("DRUM_PROJECTS_DIR")
    root = Path(override) if override else DATA_PROJECTS_DIR
    check_storage(DATA_PROJECTS_DIR.parent.parent, root)
    if os.environ.get("DRUM_DATA_DIR"):
        check_path(Path(os.environ["DRUM_DATA_DIR"]))
    return root


def get_projects_root() -> Path:
    root = storage_ready()
    if not root.is_dir():
        if root.is_symlink() or (root == DATA_PROJECTS_DIR and (root.parent / "ssd.json").exists()):
            raise StorageUnavailable()
        root.mkdir(parents=True, exist_ok=True)
    return root


def get_data_dir() -> Path:
    """Directory holding the job queue and the heavy-work lock (DRUM_DATA_DIR overrides; default <repo>/data)."""
    override = os.environ.get("DRUM_DATA_DIR")
    root = Path(override) if override else DATA_PROJECTS_DIR.parent
    check_path(root)
    root.mkdir(parents=True, exist_ok=True)
    return root


WAIT_MESSAGE = "等待另一個分析完成..."
PERSIST_MIN_INTERVAL_S = 2.0


class JobState(BaseModel):
    job_id: str
    project_id: str
    title: str
    source_type: Literal["upload", "url", "drum_track", "stems_pack", "instruments"]
    status: Literal["queued", "running", "done", "error", "cancelled"]
    stage: int
    total_stages: int
    progress: float
    message: str
    error: Optional[str] = None
    created_at: float
    updated_at: float
    batch_id: Optional[str] = None
    queue_position: Optional[int] = None  # 1 = next to run; only set while queued (computed on read)
    waiting_for_lock: bool = False  # picked up by the worker but another analysis holds the heavy-work lock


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
    """Manages serialized background analysis jobs, SSE subscribers and the persisted queue."""

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, JobState] = {}
        self._payloads: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []  # FIFO order of submission (executor order)
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]]] = {}
        self._fixed_data_dir = Path(data_dir) if data_dir is not None else None
        self._persist_lock = threading.Lock()
        self._last_persist = 0.0
        self._recovered = False
        # Strictly 1 worker so two Demucs/DrumSep jobs never compete for 16 GB MPS RAM
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="drum-worker")

    # ---- paths -------------------------------------------------------------
    @property
    def data_dir(self) -> Path:
        if self._fixed_data_dir is not None:
            self._fixed_data_dir.mkdir(parents=True, exist_ok=True)
            return self._fixed_data_dir
        return get_data_dir()

    @property
    def queue_path(self) -> Path:
        return self.data_dir / "jobs" / "queue.json"

    @property
    def lock_path(self) -> Path:
        return lock_path_for(self.data_dir)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)

    # ---- project ids -------------------------------------------------------
    def allocate_project_id(self, hint: str) -> str:
        root = get_projects_root()
        base = _slugify_project_id(hint)
        cand = base
        if (root / cand).exists():
            cand = f"{base}-{uuid.uuid4().hex[:6]}"
        return cand

    def reserve_project_id(self, hint: str) -> str:
        """Like allocate_project_id, but creates the directory so concurrent/batch requests never share an id."""
        root = get_projects_root()
        base = _slugify_project_id(hint)
        cand = base
        while True:
            try:
                (root / cand).mkdir(parents=True, exist_ok=False)
                return cand
            except FileExistsError:
                cand = f"{base}-{uuid.uuid4().hex[:6]}"

    # ---- reads -------------------------------------------------------------
    def _view(self, job: JobState) -> JobState:
        """Copy with the queue position filled in (call with self._lock held)."""
        if job.status != "queued":
            return job.model_copy(update={"queue_position": None})
        queued = [j for j in self._order if self._jobs[j].status == "queued"]
        pos = queued.index(job.job_id) + 1 if job.job_id in queued else None
        return job.model_copy(update={"queue_position": pos})

    def list_jobs(self, batch_id: Optional[str] = None) -> list[JobState]:
        with self._lock:
            jobs = [j for j in self._jobs.values() if batch_id is None or j.batch_id == batch_id]
            return [self._view(j) for j in sorted(jobs, key=lambda j: j.created_at, reverse=True)]

    def get_job(self, job_id: str) -> Optional[JobState]:
        with self._lock:
            j = self._jobs.get(job_id)
            return self._view(j) if j else None

    def active_project_ids(self) -> set[str]:
        with self._lock:
            return {j.project_id for j in self._jobs.values() if j.status in ("queued", "running")}

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, q))
            cur = self._jobs.get(job_id)
            if cur is not None:
                q.put_nowait(self._view(cur).model_dump())
        return q

    def unsubscribe(self, job_id: str, q: asyncio.Queue) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [(lp, qq) for lp, qq in subs if qq is not q]

    # ---- state changes -----------------------------------------------------
    def _emit(self, job_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, payload)
            except RuntimeError:
                pass

    def _update(self, job_id: str, **kwargs: object) -> None:
        with self._lock:
            cur = self._jobs[job_id]
            updated = cur.model_copy(update={**kwargs, "updated_at": time.time()})
            self._jobs[job_id] = updated
            payload = updated.model_dump()
        self._emit(job_id, payload)
        self._persist(force=updated.status != cur.status or updated.stage != cur.stage or updated.waiting_for_lock != cur.waiting_for_lock)

    def _persist(self, force: bool = False) -> None:
        """Write the queue file atomically (progress-only ticks are throttled)."""
        now = time.time()
        with self._persist_lock:
            if not force and now - self._last_persist < PERSIST_MIN_INTERVAL_S:
                return
            self._last_persist = now
            with self._lock:
                records = [
                    {"job": self._jobs[j].model_dump(), "payload": self._payloads.get(j, {})}
                    for j in self._order
                    if j in self._jobs
                ]
            try:
                save_records(self.queue_path, records)
            except Exception:
                logger.exception("Could not persist job queue to %s", self.queue_path)

    def _register(self, job: JobState, payload: dict[str, Any]) -> JobState:
        with self._lock:
            self._jobs[job.job_id] = job
            self._payloads[job.job_id] = payload
            self._order.append(job.job_id)
        self._persist(force=True)
        self._executor.submit(self._dispatch, job.job_id)
        with self._lock:
            return self._view(self._jobs[job.job_id])

    def _dispatch(self, job_id: str) -> None:
        """Executor entry point: skip cancelled jobs, otherwise mark running and call the matching worker."""
        with self._lock:
            job = self._jobs[job_id]
            if job.status != "queued":
                return
            self._jobs[job_id] = job.model_copy(update={"status": "running", "updated_at": time.time()})
            p = self._payloads[job_id]
        try:
            if job.source_type == "upload":
                self._run_upload_worker(job_id, Path(p["audio_path"]), job.project_id, job.title, p["bpm_hint"])
            elif job.source_type == "url":
                self._run_url_worker(job_id, p["url"], job.project_id, p.get("title"), p["bpm_hint"])
            elif job.source_type == "drum_track":
                dt = Path(p["drum_track"]) if p.get("drum_track") else None
                self._run_drum_track_worker(job_id, job.project_id, dt)
            elif job.source_type == "stems_pack":
                self._run_stems_pack_worker(job_id, job.project_id, job.title, p.get("origin", "song"))
            else:
                self._run_instruments_worker(job_id, job.project_id)
        except Exception as exc:  # workers handle their own errors; this guards the dispatch itself
            logger.exception("Job %s crashed", job_id)
            self._update(job_id, status="error", error=str(exc), message=f"處理失敗：{exc}", waiting_for_lock=False)

    @contextmanager
    def _heavy(self, job_id: str) -> Iterator[None]:
        """Hold the shared heavy-work lock for the memory-heavy part of a job; released on success and on error."""
        lock = HeavyWorkLock(self.lock_path)
        if not lock.try_acquire():
            self._update(job_id, waiting_for_lock=True, message=WAIT_MESSAGE)
            lock.acquire()
            self._update(job_id, waiting_for_lock=False, message="輪到這首了，開始分析...")
        try:
            storage_ready()
            yield
        finally:
            lock.release()

    # ---- cancel / restart recovery ----------------------------------------
    def cancel_job(self, job_id: str) -> JobState:
        """Cancel a queued job. Running jobs are never killed. Raises KeyError (unknown) / ValueError (not queued)."""
        with self._lock:
            cur = self._jobs.get(job_id)
            if cur is None:
                raise KeyError(job_id)
            if cur.status != "queued":
                raise ValueError(f"只能取消排隊中的任務（目前狀態：{cur.status}）。")
            updated = cur.model_copy(update={"status": "cancelled", "message": "已取消", "updated_at": time.time()})
            self._jobs[job_id] = updated
            payload = updated.model_dump()
        self._emit(job_id, payload)
        self._persist(force=True)
        self._cleanup_cancelled(updated)
        return self.get_job(job_id) or updated

    def _cleanup_cancelled(self, job: JobState) -> None:
        """A cancelled upload/url job leaves a project dir it created itself; remove it only if it holds nothing else."""
        if job.source_type not in ("upload", "url"):
            return
        project_dir = get_projects_root() / job.project_id
        mine = {"source_url.json", "source.sha1.json"}
        if not project_dir.is_dir() or (project_dir / "score.json").exists():
            return
        names = {p.name for p in project_dir.iterdir()}
        if all(n in mine or n.startswith("source.") for n in names):
            shutil.rmtree(project_dir, ignore_errors=True)

    def _payload_problem(self, job: JobState, payload: dict[str, Any]) -> Optional[str]:
        if job.source_type == "upload" and not Path(payload.get("audio_path", "")).exists():
            return "上傳的音檔已不存在，無法重新排程。"
        if job.source_type == "drum_track" and payload.get("drum_track") and not Path(payload["drum_track"]).exists():
            return "暫存的鼓軌檔已不存在，無法重新排程。"
        if job.source_type in ("drum_track", "stems_pack", "instruments") and not (get_projects_root() / job.project_id / "score.json").exists():
            return "找不到歌曲專案，無法重新排程。"
        return None

    def recover(self) -> int:
        """Load the persisted queue; queued/running jobs are re-enqueued (running ones restart from scratch). Returns the count."""
        if self._recovered:
            return 0
        self._recovered = True
        count = 0
        for rec in sorted(load_records(self.queue_path), key=lambda r: r["job"].get("created_at", 0)):
            try:
                job = JobState(**rec["job"])
            except Exception:
                logger.warning("Skipping unreadable job record %s", rec.get("job", {}).get("job_id"))
                continue
            payload = rec["payload"]
            if job.status in ("queued", "running"):
                problem = self._payload_problem(job, payload)
                if problem:
                    job = job.model_copy(update={"status": "error", "error": problem, "message": problem, "waiting_for_lock": False})
                else:
                    job = job.model_copy(update={
                        "status": "queued", "stage": 0 if job.source_type == "url" else 1, "progress": 0.0,
                        "message": "服務重啟，已重新排入佇列", "waiting_for_lock": False, "error": None, "updated_at": time.time(),
                    })
                    count += 1
                    with self._lock:
                        self._jobs[job.job_id] = job
                        self._payloads[job.job_id] = payload
                        self._order.append(job.job_id)
                    self._executor.submit(self._dispatch, job.job_id)
                    continue
            with self._lock:
                self._jobs[job.job_id] = job
                self._payloads[job.job_id] = payload
                self._order.append(job.job_id)
        self._persist(force=True)
        return count

    # ---- submissions -------------------------------------------------------
    def submit_upload_job(
        self,
        audio_path: Path,
        project_id: str,
        title: str,
        bpm_hint: str = "auto",
        batch_id: Optional[str] = None,
    ) -> JobState:
        now = time.time()
        job = JobState(
            job_id=uuid.uuid4().hex[:12],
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
            batch_id=batch_id,
        )
        return self._register(job, {"audio_path": str(audio_path), "bpm_hint": bpm_hint})

    def submit_url_job(
        self,
        url: str,
        project_id: str,
        title: Optional[str],
        bpm_hint: str = "auto",
        batch_id: Optional[str] = None,
    ) -> JobState:
        now = time.time()
        display_title = (title or "").strip() or "從連結擷取中..."
        job = JobState(
            job_id=uuid.uuid4().hex[:12],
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
            batch_id=batch_id,
        )
        return self._register(job, {"url": url, "title": title, "bpm_hint": bpm_hint})

    def submit_drum_track_job(self, project_id: str, title: str, drum_track: Optional[Path]) -> JobState:
        """Re-transcribe an existing song from an uploaded drum track (or revert when ``drum_track`` is None)."""
        now = time.time()
        job = JobState(
            job_id=uuid.uuid4().hex[:12],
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
        return self._register(job, {"drum_track": str(drum_track) if drum_track else None})

    def submit_instruments_job(self, project_id: str, title: str) -> JobState:
        """Separate guitar/bass/vocals/piano/other for the mixer."""
        now = time.time()
        job = JobState(
            job_id=uuid.uuid4().hex[:12], project_id=project_id, title=title, source_type="instruments", status="queued",
            stage=1, total_stages=1, progress=0.0, message="已加入排程：分離樂器...", created_at=now, updated_at=now,
        )
        return self._register(job, {})

    def submit_stems_pack_job(self, project_id: str, title: str, origin: Literal["song", "bar"] = "song") -> JobState:
        """Separate guitar/bass/vocals/piano (once) and zip all stems for download."""
        now = time.time()
        job = JobState(
            job_id=uuid.uuid4().hex[:12],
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
        return self._register(job, {"origin": origin})

    def _run_instruments_worker(self, job_id: str, project_id: str) -> None:
        self._update(job_id, status="running", progress=0.1, message="正在用 htdemucs_6s 分離吉他、貝斯、人聲、鋼琴...")
        try:
            with self._heavy(job_id):
                separate_instruments(get_projects_root() / project_id, MODEL_CACHE_DIR)
            self._update(job_id, status="done", progress=1.0, message="樂器分離完成，混音台已加入吉他、貝斯、人聲、鋼琴、其他")
        except Exception as exc:
            logger.exception("Instruments job %s failed", job_id)
            self._update(job_id, status="error", error=str(exc), message=f"分離失敗：{exc}")

    def _run_stems_pack_worker(self, job_id: str, project_id: str, title: str, origin: str = "song") -> None:
        self._update(job_id, status="running", stage=1, progress=0.02, message="開始準備 WAV 分軌包...")
        try:
            with self._heavy(job_id):
                build_stems_pack(
                    get_projects_root() / project_id,
                    MODEL_CACHE_DIR,
                    title,
                    origin=origin,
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

            with self._heavy(job_id):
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

            with self._heavy(job_id):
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

            with self._heavy(job_id):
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
