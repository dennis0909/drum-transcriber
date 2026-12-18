"""WAV stem pack: every separated part of a song, sample-aligned from 0 s, in one zip for a DAW."""

from __future__ import annotations

import re
import zipfile
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from app.models.score import ScoreDocument
from pathlib import Path
from typing import Callable, Optional

from app.pipeline.orchestrator import _find_source_audio
from app.pipeline.stage1_separate import DRUM_SUB_STEMS, INSTRUMENT_STEMS, split_instruments

PACK_NAME = "stems_pack.zip"
BAR_PACK_NAME = "stems_pack_bar.zip"
INSTRUMENTS_DIR = "instruments"
METRONOME_NAME = "metronome_click.wav"


def instruments_ready(project_dir: Path) -> bool:
    inst = Path(project_dir) / "stems" / INSTRUMENTS_DIR
    return all((inst / f"{n}.wav").exists() for n in INSTRUMENT_STEMS)


def render_metronome_wav(project_dir: Path, origin: str = "song") -> Path:
    """Quarter-note clicks on the AI beat grid, beat 1 accented, same length/rate as the drum stem."""
    project_dir = Path(project_dir)
    from app.pipeline.stage4_audio import timeline_origin
    out = project_dir / "exports" / (METRONOME_NAME if origin == "song" else "click_bar.wav")
    score_path = project_dir / "score.json"
    if origin not in ("song", "bar"):
        raise ValueError("Unsupported time origin")
    if out.exists() and out.stat().st_mtime >= score_path.stat().st_mtime:
        return out
    info = sf.info(str(project_dir / "stems" / "drums.wav"))
    sr, n = info.samplerate, info.frames
    score = ScoreDocument.model_validate_json(score_path.read_text(encoding="utf-8"))
    zero = timeline_origin(score, origin)
    n = max(0, n - round(zero * sr))
    y = np.zeros(n, dtype=np.float32)
    dur = int(0.05 * sr)
    t = np.arange(dur) / sr
    env = np.exp(-t / 0.012).astype(np.float32)
    clicks = {
        True: (0.5 * np.sign(np.sin(2 * np.pi * 1500 * t)) * env).astype(np.float32),
        False: (0.3 * np.sign(np.sin(2 * np.pi * 1000 * t)) * env).astype(np.float32),
    }
    for beat in score.beats:
        i = int(round((beat.time_sec - zero) * sr))
        if 0 <= i < n:
            c = clicks[beat.is_downbeat][: n - i]
            y[i : i + len(c)] += c
    sf.write(str(out), np.stack([y, y], axis=1), sr, subtype="PCM_16")
    return out


def pack_entries(project_dir: Path) -> list[tuple[Path, str]]:
    """(file, name inside the zip) for everything that exists; numbered so a DAW imports them in order."""
    project_dir = Path(project_dir)
    stems, inst = project_dir / "stems", project_dir / "stems" / INSTRUMENTS_DIR
    entries = [
        (stems / "drums.wav", "01_drums.wav"),
        *[(inst / f"{n}.wav", f"{i:02d}_{n}.wav") for i, n in enumerate(INSTRUMENT_STEMS, start=2)],
        (stems / "no_drums.wav", "07_backing_no_drums.wav"),
        (project_dir / "exports" / "drums_synth.wav", "08_transcribed_drums.wav"),
        (project_dir / "exports" / METRONOME_NAME, "09_metronome.wav"),
        *[(stems / f"{n}.wav", f"drum_parts/{n}.wav") for n in DRUM_SUB_STEMS],
    ]
    return [(path, name) for path, name in entries if path.exists()]


def separate_instruments(project_dir: Path, model_cache_dir: Path) -> None:
    split_instruments(_find_source_audio(project_dir), Path(project_dir) / "stems" / INSTRUMENTS_DIR, model_cache_dir)


def build_stems_pack(
    project_dir: Path,
    model_cache_dir: Path,
    title: str,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    *,
    origin: str = "song",
) -> Path:
    if origin not in ("song", "bar"):
        raise ValueError("Unsupported time origin")
    project_dir = Path(project_dir)
    if progress_cb:
        progress_cb("正在用 htdemucs_6s 分離吉他、貝斯、人聲、鋼琴...", 0.05)
    split_instruments(_find_source_audio(project_dir), project_dir / "stems" / INSTRUMENTS_DIR, model_cache_dir)
    render_metronome_wav(project_dir)

    entries = pack_entries(project_dir)
    out = project_dir / "exports" / (PACK_NAME if origin == "song" else BAR_PACK_NAME)
    inputs = [project_dir / "score.json", *(path for path, _ in entries)]
    if out.exists() and out.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in inputs):
        return out
    if progress_cb:
        progress_cb("正在打包 WAV 分軌...", 0.8)
    folder = re.sub(r'[\\/:*?"<>|]+', "_", title).strip() or project_dir.name
    # Crop the full-length click and every stem exactly once at its own sample rate.
    # Stage in the export directory so the completed zip can replace atomically.
    zero = 0.0
    if origin == "bar":
        from app.pipeline.stage4_audio import timeline_origin
        score = ScoreDocument.model_validate_json((project_dir / "score.json").read_text(encoding="utf-8"))
        zero = timeline_origin(score, origin)
    with TemporaryDirectory(dir=out.parent) as staging:
        tmp = Path(staging) / "out.zip"
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for path, name in entries:
                if zero:
                    trimmed = Path(staging) / "stem.wav"
                    with sf.SoundFile(path) as src, sf.SoundFile(
                        trimmed, "w", samplerate=src.samplerate, channels=src.channels, subtype=src.subtype
                    ) as dst:
                        skip = round(zero * src.samplerate)
                        if skip >= len(src):
                            raise ValueError(f"{name} ends before the first bar")
                        src.seek(skip)
                        for chunk in src.blocks(blocksize=65536, dtype="float64"):
                            dst.write(chunk)
                    path = trimmed
                zf.write(path, f"{folder}/{name}")
        tmp.replace(out)
    return out
