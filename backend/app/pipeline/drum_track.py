"""Attach an original (isolated) drum recording to a song so Stage 3 transcribes clean drums.

The full mix still drives beat tracking, backing and playback; only the drum stems are replaced by the uploaded
track, time-aligned to the mix. The AI-separated stems move to stems_separated/ so the song can be reverted.
Separation of a full mix can lose drum detail entirely (e.g. the second stroke of a fast kick double).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

import librosa
import numpy as np
import soundfile as sf

from app.pipeline.adtof_adapter import ACT_CACHE_NAME
from app.pipeline.stage1_separate import DRUM_SUB_STEMS, split_drum_stems

DRUM_TRACK_META = "drum_track.json"
SEPARATED_DIR = "stems_separated"
MAX_SHIFT_SEC = 30.0
MIN_ALIGN_CORR = 0.15
DRUMS_ONLY_MARGIN_DB = 20.0
_ALIGN_SR = 22050

ProgressFn = Optional[Callable[[str, float], None]]


def _onset_envelope(y: np.ndarray, sr: int, hop_sec: float) -> np.ndarray:
    """Unit-norm, zero-mean log-RMS flux; robust to level and mix differences between the two recordings."""
    hop = max(1, int(round(hop_sec * sr)))
    n = len(y) // hop
    env = np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-5
    flux = np.maximum(0.0, np.diff(np.log(env), prepend=np.log(env[0])))
    flux -= flux.mean()
    return flux / (np.linalg.norm(flux) + 1e-9)


def _dot_at_lag(a: np.ndarray, b: np.ndarray, lag: int) -> float:
    x, y = (a[lag:], b) if lag >= 0 else (a, b[-lag:])
    m = min(len(x), len(y))
    return float(np.dot(x[:m], y[:m])) if m > 0 else 0.0


def estimate_alignment(reference_drums: Path, drum_track: Path) -> tuple[float, float]:
    """Return (shift_sec, corr): drum-track events land in the song at drum_time + shift_sec.

    Coarse FFT cross-correlation on 5 ms onset envelopes within +-30 s, refined to 1 ms.
    """
    ref, _ = librosa.load(str(reference_drums), sr=_ALIGN_SR, mono=True)
    trk, _ = librosa.load(str(drum_track), sr=_ALIGN_SR, mono=True)

    a = _onset_envelope(ref, _ALIGN_SR, 0.005)
    b = _onset_envelope(trk, _ALIGN_SR, 0.005)
    size = 1 << (len(a) + len(b) - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(a, size) * np.conj(np.fft.rfft(b, size)), size)
    max_lag = int(MAX_SHIFT_SEC / 0.005)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([corr[: max_lag + 1], corr[size - max_lag :]])
    best = int(np.argmax(vals))
    coarse_lag, coarse_corr = int(lags[best]), float(vals[best])

    af = _onset_envelope(ref, _ALIGN_SR, 0.001)
    bf = _onset_envelope(trk, _ALIGN_SR, 0.001)
    fine_lag = max(range(coarse_lag * 5 - 8, coarse_lag * 5 + 9), key=lambda k: _dot_at_lag(af, bf, k))
    return fine_lag * 0.001, coarse_corr


def _write_aligned(drum_track: Path, out_path: Path, shift_sec: float, n_frames: int, sr: int) -> None:
    y, _ = librosa.load(str(drum_track), sr=sr, mono=False)
    y = np.atleast_2d(y).T.astype(np.float32)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    k = int(round(shift_sec * sr))
    y = np.concatenate([np.zeros((k, y.shape[1]), np.float32), y]) if k >= 0 else y[-k:]
    if len(y) < n_frames:
        y = np.concatenate([y, np.zeros((n_frames - len(y), y.shape[1]), np.float32)])
    y = y[:n_frames]
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.999:
        y *= 0.999 / peak
    sf.write(str(out_path), y, sr, subtype="PCM_16")


def _rms_db(path: Path) -> float:
    sq, n = 0.0, 0
    with sf.SoundFile(str(path)) as f:
        for block in f.blocks(blocksize=1 << 18, always_2d=True, dtype="float32"):
            sq += float(np.sum(np.square(block, dtype=np.float64)))
            n += block.size
    return 10.0 * float(np.log10(sq / max(n, 1) + 1e-20))


def source_is_drums_only(stems_dir: Path) -> bool:
    """The uploaded song is itself a drum recording: separation finds (almost) nothing besides drums.

    Full mixes measured no_drums 3-7 dB above drums; an isolated drum recording 40 dB below.
    """
    drums, rest = Path(stems_dir) / "drums.wav", Path(stems_dir) / "no_drums.wav"
    if not drums.exists() or not rest.exists():
        return False
    return _rms_db(rest) <= _rms_db(drums) - DRUMS_ONLY_MARGIN_DB


def drum_track_info(project_dir: Path) -> Optional[dict]:
    path = Path(project_dir) / DRUM_TRACK_META
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def attach_drum_track(project_dir: Path, uploaded: Path, model_cache_dir: Path, progress_cb: ProgressFn = None) -> dict:
    """Align ``uploaded`` to the song, split it with DrumSep and swap it in as the song's drum stems."""
    project_dir = Path(project_dir)
    stems = project_dir / "stems"
    saved = project_dir / SEPARATED_DIR
    reference = (saved if (saved / "drums.wav").exists() else stems) / "drums.wav"

    if progress_cb:
        progress_cb("正在比對鼓軌與原曲的時間位置...", 0.05)
    shift, corr = estimate_alignment(reference, uploaded)
    if corr < MIN_ALIGN_CORR:
        raise ValueError(f"鼓軌與這首歌對不上（相關係數 {corr:.2f}），請確認是同一首歌、同一個版本的鼓軌。")

    tmp = project_dir / "_drum_track_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        info = sf.info(str(reference))
        _write_aligned(uploaded, tmp / "drums.wav", shift, info.frames, info.samplerate)
        if progress_cb:
            progress_cb("正在用 MDX23C 細分原始鼓軌的 6 個聲部...", 0.15)
        split_drum_stems(tmp / "drums.wav", tmp, model_cache_dir)

        if not (saved / "drums.wav").exists():
            saved.mkdir(exist_ok=True)
            for name in ("drums", *DRUM_SUB_STEMS):
                if (stems / f"{name}.wav").exists():
                    shutil.move(str(stems / f"{name}.wav"), str(saved / f"{name}.wav"))
        for name in ("drums", *DRUM_SUB_STEMS):
            shutil.move(str(tmp / f"{name}.wav"), str(stems / f"{name}.wav"))
        (stems / ACT_CACHE_NAME).unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    for old in project_dir.glob("drum_track.*"):
        if old.name != DRUM_TRACK_META:
            old.unlink()
    stored = project_dir / f"drum_track{uploaded.suffix.lower()}"
    shutil.copy2(uploaded, stored)
    meta = {"file": stored.name, "shift_sec": round(shift, 4), "alignment_corr": round(corr, 3), "attached_at": time.time()}
    (project_dir / DRUM_TRACK_META).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return meta


def detach_drum_track(project_dir: Path) -> None:
    """Restore the AI-separated drum stems and forget the attached drum track."""
    project_dir = Path(project_dir)
    saved = project_dir / SEPARATED_DIR
    if not (saved / "drums.wav").exists():
        raise ValueError("這首歌沒有掛上原始鼓軌。")
    stems = project_dir / "stems"
    for wav in saved.glob("*.wav"):
        restored = stems / wav.name
        shutil.move(str(wav), str(restored))
        # A move keeps the old mtime, which would make the drum track's playback caches look current.
        os.utime(restored)
    shutil.rmtree(saved, ignore_errors=True)
    (stems / ACT_CACHE_NAME).unlink(missing_ok=True)
    for f in project_dir.glob("drum_track.*"):
        f.unlink()
