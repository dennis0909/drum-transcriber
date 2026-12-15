"""Stage 1: Two-stage neural source separation (Demucs + MDX23C-DrumSep)."""

from __future__ import annotations

import gc
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

logger = logging.getLogger(__name__)

DEMUCS_MODEL = "htdemucs_ft.yaml"
DRUMSEP_MODEL = "MDX23C-DrumSep-aufr33-jarredou.ckpt"
INSTRUMENT_MODEL = "htdemucs_6s.yaml"
INSTRUMENT_STEMS: tuple[str, ...] = ("guitar", "bass", "vocals", "piano", "other")

CANONICAL_STEMS: tuple[str, ...] = (
    "drums",
    "no_drums",
    "kick",
    "snare",
    "toms",
    "hh",
    "ride",
    "crash",
)
DRUM_SUB_STEMS: tuple[str, ...] = ("kick", "snare", "toms", "hh", "ride", "crash")


def _release_torch_memory(separator: object | None = None) -> None:
    """Explicitly release Separator model weights and Apple Silicon MPS cache."""
    if separator is not None:
        del separator
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _resolve_output_paths(output_files: list[str], output_dir: Path) -> list[Path]:
    resolved: list[Path] = []
    for raw in output_files:
        p = Path(raw)
        if not p.is_absolute():
            p = output_dir / p
        resolved.append(p)
    return resolved


def _extract_stem_tag(path: Path) -> str:
    """Extract stem label from audio-separator output filename, e.g. 'song_(Drums)_model.wav'."""
    matches = re.findall(r"_\(([^)]+)\)", path.stem)
    if matches:
        return matches[-1].strip().lower()
    return path.stem.lower()


def _map_drum_sub_stem(tag: str) -> Optional[str]:
    t = tag.lower()
    if "kick" in t or "bombo" in t:
        return "kick"
    if "snare" in t or "redoblante" in t:
        return "snare"
    if "tom" in t:
        return "toms"
    if "hh" in t or "hihat" in t or "hi-hat" in t or "hi_hat" in t:
        return "hh"
    if "ride" in t:
        return "ride"
    if "crash" in t:
        return "crash"
    return None


def _mix_non_drum_stems(stem_paths: list[Path], out_path: Path) -> None:
    """Sum non-drum stems into a clip-safe backing track WAV."""
    arrays: list[np.ndarray] = []
    sample_rate: Optional[int] = None
    max_len = 0
    max_ch = 1

    for p in stem_paths:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if sample_rate is None:
            sample_rate = sr
        elif sr != sample_rate:
            raise ValueError(f"Mismatched sample rates in stems: {sr} vs {sample_rate}")
        arrays.append(data)
        max_len = max(max_len, data.shape[0])
        max_ch = max(max_ch, data.shape[1])

    if not arrays or sample_rate is None:
        raise RuntimeError("No non-drum stems available to mix backing track.")

    mix = np.zeros((max_len, max_ch), dtype=np.float32)
    for arr in arrays:
        if arr.shape[1] == 1 and max_ch == 2:
            arr = np.repeat(arr, 2, axis=1)
        mix[: arr.shape[0], : arr.shape[1]] += arr

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 0.96:
        mix *= 0.95 / peak

    sf.write(str(out_path), mix, sample_rate, subtype="PCM_16")


def split_drum_stems(drums_path: Path, stems_dir: Path, model_cache_dir: Path) -> dict[str, Path]:
    """Stage 1B: split a drums-only track into the 6 canonical sub-stems with MDX23C-DrumSep."""
    from audio_separator.separator import Separator

    stems_dir = Path(stems_dir)
    tmp_1b = stems_dir / "_tmp_1b"
    shutil.rmtree(tmp_1b, ignore_errors=True)
    tmp_1b.mkdir(parents=True, exist_ok=True)
    try:
        sep_1b = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(model_cache_dir),
            output_dir=str(tmp_1b),
            output_format="WAV",
            use_soundfile=False,
        )
        sep_1b.load_model(model_filename=DRUMSEP_MODEL)
        paths_1b = _resolve_output_paths(sep_1b.separate(str(drums_path)), tmp_1b)

        out: dict[str, Path] = {}
        for p in paths_1b:
            mapped = _map_drum_sub_stem(_extract_stem_tag(p))
            if mapped is not None and p.exists():
                out[mapped] = stems_dir / f"{mapped}.wav"
                shutil.move(str(p), str(out[mapped]))
        _release_torch_memory(sep_1b)

        missing = [s for s in DRUM_SUB_STEMS if s not in out]
        if missing:
            raise RuntimeError(f"DrumSep did not produce all 6 required stems. Missing: {missing}, got: {paths_1b}")
        return out
    finally:
        shutil.rmtree(tmp_1b, ignore_errors=True)


def _attach_optional_vocals(stems_dir: Path, paths: dict[str, Path]) -> dict[str, Path]:
    """Attach optional cached vocals stem (from Stage 1A or Stage 1C) when present on disk."""
    for cand in (stems_dir / "vocals.wav", stems_dir / "instruments" / "vocals.wav"):
        if cand.exists() and cand.stat().st_size > 1024:
            paths["vocals"] = cand
            break
    return paths


def separate_audio(
    audio_path: Path,
    stems_dir: Path,
    model_cache_dir: Path,
    force: bool = False,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> dict[str, Path]:
    """Run two-stage separation (Demucs htdemucs_ft + MDX23C-DrumSep 6-stem).

    Returns mapping from canonical stem name to WAV file path.
    """
    stems_dir = Path(stems_dir)
    model_cache_dir = Path(model_cache_dir)
    stems_dir.mkdir(parents=True, exist_ok=True)
    model_cache_dir.mkdir(parents=True, exist_ok=True)

    canonical_paths = {name: stems_dir / f"{name}.wav" for name in CANONICAL_STEMS}
    if not force and all(p.exists() and p.stat().st_size > 1024 for p in canonical_paths.values()):
        if progress_cb:
            progress_cb("已命中分軌快取，跳過音源分離", 1.0)
        return _attach_optional_vocals(stems_dir, canonical_paths)

    from audio_separator.separator import Separator

    tmp_1a = stems_dir / "_tmp_1a"
    shutil.rmtree(tmp_1a, ignore_errors=True)
    tmp_1a.mkdir(parents=True, exist_ok=True)

    try:
        # Stage 1A: Full mix -> Drums + No-Drums (plus preserved vocals stem)
        if progress_cb:
            progress_cb("Stage 1A: 正在使用 Demucs (htdemucs_ft) 分離純鼓軌...", 0.1)

        sep_1a = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(model_cache_dir),
            output_dir=str(tmp_1a),
            output_format="WAV",
            use_soundfile=False,
        )
        sep_1a.load_model(model_filename=DEMUCS_MODEL)
        raw_1a = sep_1a.separate(str(audio_path))
        paths_1a = _resolve_output_paths(raw_1a, tmp_1a)

        drums_src: Optional[Path] = None
        vocals_src: Optional[Path] = None
        non_drum_srcs: list[Path] = []
        for p in paths_1a:
            tag = _extract_stem_tag(p)
            if tag == "drums" or "drums" in tag:
                drums_src = p
            else:
                non_drum_srcs.append(p)
                if tag == "vocals" or "vocals" in tag:
                    vocals_src = p

        if drums_src is None or not drums_src.exists():
            raise RuntimeError(f"Demucs did not produce a Drums stem: {paths_1a}")

        shutil.move(str(drums_src), str(canonical_paths["drums"]))
        if non_drum_srcs:
            _mix_non_drum_stems(non_drum_srcs, canonical_paths["no_drums"])
        else:
            raise RuntimeError("Demucs did not produce non-drum stems for backing track.")

        if vocals_src is not None and vocals_src.exists():
            shutil.move(str(vocals_src), str(stems_dir / "vocals.wav"))

        _release_torch_memory(sep_1a)

        # Stage 1B: Drums -> 6 drum sub-stems
        if progress_cb:
            progress_cb("Stage 1B: 正在使用 MDX23C-DrumSep 細分 6 軌鼓組聲部...", 0.55)
        split_drum_stems(canonical_paths["drums"], stems_dir, model_cache_dir)

        if progress_cb:
            progress_cb("Stage 1 完成：已取得純鼓軌、無鼓伴奏及 6 軌獨立鼓組", 1.0)
        return _attach_optional_vocals(stems_dir, canonical_paths)
    finally:
        shutil.rmtree(tmp_1a, ignore_errors=True)


def split_instruments(audio_path: Path, out_dir: Path, model_cache_dir: Path) -> dict[str, Path]:
    """Stage 1C (on demand): full mix -> guitar / bass / vocals / piano / other with Demucs htdemucs_6s.

    Output is sample-aligned with the Stage 1A stems (same source, same length). Skipped when already newer
    than the source audio.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {name: out_dir / f"{name}.wav" for name in INSTRUMENT_STEMS}
    src_mtime = Path(audio_path).stat().st_mtime
    if all(t.exists() and t.stat().st_mtime >= src_mtime for t in targets.values()):
        return targets

    from audio_separator.separator import Separator

    tmp = out_dir / "_tmp_6s"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    sep = None
    try:
        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(model_cache_dir),
            output_dir=str(tmp),
            output_format="WAV",
            use_soundfile=False,
        )
        sep.load_model(model_filename=INSTRUMENT_MODEL)
        for path in _resolve_output_paths(sep.separate(str(audio_path)), tmp):
            tag = _extract_stem_tag(path)
            if tag in targets:
                shutil.move(str(path), str(targets[tag]))
        missing = [n for n, t in targets.items() if not t.exists()]
        if missing:
            raise RuntimeError(f"htdemucs_6s did not produce: {missing}")
        return targets
    finally:
        _release_torch_memory(sep)
        shutil.rmtree(tmp, ignore_errors=True)
