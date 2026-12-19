"""Pipeline orchestrator connecting Stages 1-5 with progress callbacks and caching."""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

from app.models.score import ScoreDocument
from app.pipeline.drum_track import drum_track_info, source_is_drums_only
from app.pipeline.stage1_separate import CANONICAL_STEMS, separate_audio
from app.pipeline.stage2_structure import analyze_structure, build_beat_points, sync_section_times
from app.pipeline.event_trace import local_trace, experimental
from app.pipeline.stage3_transcribe import transcribe_drums
from app.pipeline.stage4_audio import export_audio_and_midi, normalize_drum_kit
from app.pipeline.stage5_pdf import export_pdf
from app.pipeline.tempo import refresh

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PROJECTS_DIR = PROJECT_ROOT / "data" / "projects"
# Frozen copies of the benchmark songs for tests/tools, separate from the user's library (data/projects).
BENCHMARKS_DIR = PROJECT_ROOT / "data" / "benchmarks"
MODEL_CACHE_DIR = PROJECT_ROOT / "model_cache"

ProgressCallback = Callable[[int, str, float], None]

# Sources whose changes alter transcription output; stems (Stage 1) are cached inputs, Stages 4-5 are renders.
PIPELINE_REV_SOURCES = ("stage2_structure.py", "stage3_transcribe.py", "adtof_adapter.py", "event_trace.py", "diagnostics.py", "recovery.py", "nuance.py", "tempo.py", "strike_grid.py", "articulation.py")


def pipeline_revision() -> str:
    """Short content hash of the Stage 2-3 sources, stored in score meta to detect stale transcriptions."""
    digest = hashlib.sha1()
    for name in PIPELINE_REV_SOURCES:
        digest.update((Path(__file__).parent / name).read_bytes())
    digest.update(",".join(r for r in ("D03","D04","D05") if experimental(r)).encode())
    return digest.hexdigest()[:12]


# Stamped into new scores: a long-running service keeps executing the code it imported after the files change.
LOADED_PIPELINE_REV = pipeline_revision()


def _stored_bpm_hint(project_dir: Path) -> Optional[str]:
    """The tempo choice made at upload, so re-runs (drum track, regen) keep the same bar structure."""
    score_path = project_dir / "score.json"
    if not score_path.exists():
        return None
    try:
        return ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8")).meta.models_used.get("bpm_hint")
    except ValueError:
        return None


def _slugify_project_id(raw: str) -> str:
    slug = re.sub(r"[^\w\-]+", "-", raw.strip().lower()).strip("-")
    return slug or f"song-{int(time.time())}"


def _find_source_audio(project_dir: Path) -> Path:
    for ext in (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac"):
        cand = project_dir / f"source{ext}"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"No source.<ext> audio file found in {project_dir}")


def run_full_pipeline(
    audio_path: Path,
    title: Optional[str] = None,
    project_id: Optional[str] = None,
    bpm_hint: Optional[str] = None,
    force_separate: bool = False,
    projects_root: Path = DATA_PROJECTS_DIR,
    model_cache_dir: Path = MODEL_CACHE_DIR,
    progress_cb: Optional[ProgressCallback] = None,
    drum_kit: Optional[str] = None,
) -> tuple[Path, ScoreDocument]:
    """Execute full 5-stage drum transcription pipeline and persist project artifacts."""
    audio_path = Path(audio_path).expanduser().resolve()
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    song_title = title or audio_path.stem
    pid = _slugify_project_id(project_id or song_title)
    project_dir = Path(projects_root) / pid
    if bpm_hint is None:
        bpm_hint = _stored_bpm_hint(project_dir)
    stems_dir = project_dir / "stems"
    exports_dir = project_dir / "exports"
    project_dir.mkdir(parents=True, exist_ok=True)
    stems_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)

    ext = audio_path.suffix.lower() or ".mp3"
    source_copy = project_dir / f"source{ext}"
    if source_copy.resolve() != audio_path:
        shutil.copy2(str(audio_path), str(source_copy))

    def _emit(stage: int) -> Optional[Callable[[str, float], None]]:
        if not progress_cb:
            return None
        return lambda msg, frac: progress_cb(stage, msg, frac)

    # Stage 1: Two-stage neural separation
    stems = separate_audio(
        source_copy,
        stems_dir=stems_dir,
        model_cache_dir=model_cache_dir,
        force=force_separate,
        progress_cb=_emit(1),
    )

    # Stage 2: Beat, Downbeat, BPM curve, Half-Time & Structure
    meta, beat_points, sections, bar_frames = analyze_structure(
        source_copy,
        stems=stems,
        title=song_title,
        bpm_hint=bpm_hint,
        progress_cb=_emit(2),
    )

    # Stage 3: 8+ Voice Transcription & Quantization
    attached = drum_track_info(project_dir)
    drums_only = attached is None and source_is_drums_only(stems_dir)
    with local_trace(project_dir):
        bars = transcribe_drums(
            stems=stems,
            bar_frames=bar_frames,
            sections=sections,
            beats_per_bar=meta.beats_per_bar,
            progress_cb=_emit(3),
            models_used_out=meta.models_used,
            clean_drums=attached is not None or drums_only,
            mix_audio=source_copy,
        )
    # Stage 3 phase-aligns bar_frames onto the drum attacks in place; re-derive what Stage 2 built from them.
    beat_points = build_beat_points(bar_frames)
    sync_section_times(sections, bar_frames)

    meta.models_used["pipeline_rev"] = LOADED_PIPELINE_REV
    if bpm_hint in ("1x", "2x"):
        meta.models_used["bpm_hint"] = bpm_hint
    if drums_only:
        meta.models_used["drum_audio"] = "純鼓錄音（無伴奏），以乾淨鼓軌模式採譜"
    if attached:
        meta.models_used["drum_source"] = (
            f"原始鼓軌 {attached['file']}（對齊 {attached['shift_sec'] * 1000:+.0f} ms，相關 {attached['alignment_corr']:.2f}）"
        )
    if drum_kit:
        meta.drum_kit = normalize_drum_kit(drum_kit)

    score = ScoreDocument(
        meta=meta,
        beats=beat_points,
        sections=sections,
        bars=bars,
    )
    refresh(score)
    score_path = project_dir / "score.json"
    write_score_atomic(score_path, score)

    # Preserve a new recognition independently of subsequent user corrections.
    history = project_dir / ".score-history"
    history.mkdir(mode=0o700, exist_ok=True)
    write_score_atomic(history / "recognition.json", score)

    # Stage 4: Drum synth, MIDI, comparison MP3s
    audio_exports = export_audio_and_midi(
        score=score,
        source_audio=source_copy,
        stems=stems,
        exports_dir=exports_dir,
        drum_kit=score.meta.drum_kit,
        progress_cb=_emit(4),
    )

    # Stage 5: Vector SVG -> Chrome Headless PDF
    pdf_path = export_pdf(
        score=score,
        exports_dir=exports_dir,
        progress_cb=_emit(5),
    )

    score.exports = {
        "pdf": str(pdf_path),
        "html": str(exports_dir / "drum_score.html"),
        "midi": str(audio_exports["midi"]),
        "compare_mp3": str(audio_exports["compare_mp3"]),
        "backing_plus_mp3": str(audio_exports["backing_plus_mp3"]),
        "drums_synth_wav": str(audio_exports["drums_synth_wav"]),
    }
    write_score_atomic(score_path, score)
    return project_dir, score


def re_export_project(
    project_dir: Path,
    progress_cb: Optional[ProgressCallback] = None,
) -> ScoreDocument:
    """Re-run Stages 4-5 from an existing (possibly user-edited) score.json."""
    project_dir = Path(project_dir).expanduser().resolve()
    score_path = project_dir / "score.json"
    if not score_path.exists():
        raise FileNotFoundError(f"score.json not found in {project_dir}")

    score = ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8"))
    source_audio = _find_source_audio(project_dir)
    stems_dir = project_dir / "stems"
    stems = {name: stems_dir / f"{name}.wav" for name in CANONICAL_STEMS}
    exports_dir = project_dir / "exports"

    def _emit(stage: int) -> Optional[Callable[[str, float], None]]:
        if not progress_cb:
            return None
        return lambda msg, frac: progress_cb(stage, msg, frac)

    audio_exports = export_audio_and_midi(
        score=score,
        source_audio=source_audio,
        stems=stems,
        exports_dir=exports_dir,
        drum_kit=score.meta.drum_kit,
        progress_cb=_emit(4),
    )
    pdf_path = export_pdf(
        score=score,
        exports_dir=exports_dir,
        progress_cb=_emit(5),
    )

    score.exports = {
        "pdf": str(pdf_path),
        "html": str(exports_dir / "drum_score.html"),
        "midi": str(audio_exports["midi"]),
        "compare_mp3": str(audio_exports["compare_mp3"]),
        "backing_plus_mp3": str(audio_exports["backing_plus_mp3"]),
        "drums_synth_wav": str(audio_exports["drums_synth_wav"]),
    }
    write_score_atomic(score_path, score)
    return score


def re_synth_project(
    project_dir: Path,
    drum_kit: str,
    progress_cb: Optional[ProgressCallback] = None,
) -> ScoreDocument:
    """Re-synthesize only Stage 4 audio & MIDI using the selected drum kit."""
    project_dir = Path(project_dir).expanduser().resolve()
    score_path = project_dir / "score.json"
    if not score_path.exists():
        raise FileNotFoundError(f"score.json not found in {project_dir}")

    score = ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8"))
    source_audio = _find_source_audio(project_dir)
    stems_dir = project_dir / "stems"
    stems = {name: stems_dir / f"{name}.wav" for name in CANONICAL_STEMS}
    exports_dir = project_dir / "exports"

    kit_id = normalize_drum_kit(drum_kit)
    score.meta.drum_kit = kit_id

    audio_exports = export_audio_and_midi(
        score=score,
        source_audio=source_audio,
        stems=stems,
        exports_dir=exports_dir,
        drum_kit=kit_id,
        progress_cb=(lambda msg, frac: progress_cb(4, msg, frac)) if progress_cb else None,
    )

    score.exports.update(
        {
            "midi": str(audio_exports["midi"]),
            "compare_mp3": str(audio_exports["compare_mp3"]),
            "backing_plus_mp3": str(audio_exports["backing_plus_mp3"]),
            "drums_synth_wav": str(audio_exports["drums_synth_wav"]),
        }
    )
    write_score_atomic(score_path, score)
    return score

def write_score_atomic(path: Path, score: ScoreDocument) -> None:
    """Readers see either complete version, including during re-export."""
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(score.model_dump_json(indent=2), encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
