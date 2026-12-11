"""WAV stem pack: every separated part of a song, sample-aligned from 0 s, in one zip for a DAW."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Callable, Optional

from app.pipeline.orchestrator import _find_source_audio
from app.pipeline.stage1_separate import DRUM_SUB_STEMS, INSTRUMENT_STEMS, split_instruments

PACK_NAME = "stems_pack.zip"
INSTRUMENTS_DIR = "instruments"


def pack_entries(project_dir: Path) -> list[tuple[Path, str]]:
    """(file, name inside the zip) for everything that exists; numbered so a DAW imports them in order."""
    project_dir = Path(project_dir)
    stems, inst = project_dir / "stems", project_dir / "stems" / INSTRUMENTS_DIR
    entries = [
        (stems / "drums.wav", "01_drums.wav"),
        *[(inst / f"{n}.wav", f"{i:02d}_{n}.wav") for i, n in enumerate(INSTRUMENT_STEMS, start=2)],
        (stems / "no_drums.wav", "07_backing_no_drums.wav"),
        (project_dir / "exports" / "drums_synth.wav", "08_transcribed_drums.wav"),
        *[(stems / f"{n}.wav", f"drum_parts/{n}.wav") for n in DRUM_SUB_STEMS],
    ]
    return [(path, name) for path, name in entries if path.exists()]


def build_stems_pack(
    project_dir: Path,
    model_cache_dir: Path,
    title: str,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> Path:
    project_dir = Path(project_dir)
    if progress_cb:
        progress_cb("正在用 htdemucs_6s 分離吉他、貝斯、人聲、鋼琴...", 0.05)
    split_instruments(_find_source_audio(project_dir), project_dir / "stems" / INSTRUMENTS_DIR, model_cache_dir)

    entries = pack_entries(project_dir)
    out = project_dir / "exports" / PACK_NAME
    if out.exists() and out.stat().st_mtime >= max(p.stat().st_mtime for p, _ in entries):
        return out
    if progress_cb:
        progress_cb("正在打包 WAV 分軌...", 0.8)
    folder = re.sub(r'[\\/:*?"<>|]+', "_", title).strip() or project_dir.name
    tmp = out.with_suffix(".tmp")
    # WAV barely compresses; storing keeps packing fast.
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for path, name in entries:
            zf.write(path, f"{folder}/{name}")
    tmp.replace(out)
    return out
