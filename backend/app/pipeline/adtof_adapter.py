"""Adapter wrapping ADTOF-pytorch FrameRNN neural drum transcription for Stage 3."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from app.pipeline import event_trace as trace

logger = logging.getLogger(__name__)

# ADTOF LABELS_5 order: [35 (BD), 38 (SD), 47 (TT), 42 (HH), 49 (CY + RD)]
ADTOF_CLASS_ORDER: tuple[str, ...] = ("kick", "snare", "toms", "hh", "cymbals")
ADTOF_FPS = 100
ACT_CACHE_NAME = "adtof_act.npz"
MIX_ACT_CACHE_NAME = "adtof_act_mix.npz"
ACT_CACHE_VERSION = 1

DEFAULT_THRESHOLDS: dict[str, float] = {
    "kick": 0.22,
    "snare": 0.22,
    "toms": 0.28,
    "hh": 0.21,
    "cymbals": 0.24,
}

MIN_WAIT_SEC: dict[str, float] = {
    "kick": 0.065,  # a grace stroke 45-50 ms before a kick is written as that one kick; real 32nd doubles are ~85 ms apart
    "snare": 0.055,
    "hh": 0.055,
    "toms": 0.060,
    "cymbals": 0.095,
}


@dataclass
class AdtofOutput:
    """Picked peaks per class plus the raw [T, 5] frame activations (columns follow ADTOF_CLASS_ORDER)."""

    peaks: dict[str, list[tuple[float, float]]]
    act: np.ndarray
    fps: int = ADTOF_FPS


def _dedup_peaks_by_wait(
    times_sec: list[float],
    probs: np.ndarray,
    fps: int,
    min_wait_sec: float,
    preserve_doubles: bool = False,
) -> list[tuple[float, float]]:
    """Enforce minimum wait time between peaks, keeping the higher-probability peak."""
    n_frames = len(probs)
    if n_frames == 0:
        return []

    kept: list[tuple[float, float]] = []
    doubles = preserve_doubles or trace.experimental('D05')
    for t in sorted(times_sec):
        idx = int(np.clip(round(t * fps), 0, n_frames - 1))
        prob = float(probs[idx])
        if kept and (t - kept[-1][0]) < min_wait_sec:
            if doubles and .038 <= t-kept[-1][0] and min(prob,kept[-1][1]) >= .3:
                valley = probs[round(kept[-1][0]*fps)+1:idx]
                if len(valley) and min(valley) < .35 * min(prob,kept[-1][1]):
                    kept.append((float(t),prob))
                    continue
            if prob > kept[-1][1]:
                kept[-1] = (float(t), prob)
            continue
        kept.append((float(t), prob))
    return kept


def _pick_peaks(adtof, act: np.ndarray, thresh_map: dict[str, float], source="drums") -> dict[str, list[tuple[float, float]]]:
    thresh_vec = [float(thresh_map[name]) for name in ADTOF_CLASS_ORDER]
    picker = adtof.PeakPicker(thresholds=thresh_vec, fps=ADTOF_FPS)
    picked_dict = picker.pick(act[None, :, :], labels=adtof.LABELS_5, label_offset=0)[0]
    out: dict[str, list[tuple[float, float]]] = {}
    for col_idx, (class_name, midi_code) in enumerate(zip(ADTOF_CLASS_ORDER, adtof.LABELS_5)):
        out[class_name] = _dedup_peaks_by_wait(
            picked_dict.get(int(midi_code), []),
            act[:, col_idx],
            fps=ADTOF_FPS,
            min_wait_sec=MIN_WAIT_SEC[class_name],
            preserve_doubles=class_name == "kick",
        )
        if trace.enabled():
            kept = {t for t,_ in out[class_name]}
            for t in picked_dict.get(int(midi_code), []):
                idx = min(len(act)-1, max(0, round(float(t)*ADTOF_FPS)))
                closest = min(kept,key=lambda u:abs(t-u),default=None)
                trace.record(source,t,class_name,"peak_wait","passed" if t in kept else "merged",
                             scores=dict(zip(ADTOF_CLASS_ORDER,map(float,act[idx]))),
                             target=trace.key(source,closest,class_name) if closest is not None and t not in kept else None)
    return out


def _source_signature(path: Path) -> tuple[int, int]:
    st = path.stat()
    return int(st.st_size), int(st.st_mtime_ns)


def _load_cached_act(drums_path: Path, cache_name: str = ACT_CACHE_NAME) -> Optional[np.ndarray]:
    cache_path = drums_path.with_name(cache_name)
    if not cache_path.exists():
        return None
    try:
        with np.load(cache_path) as data:
            size, mtime_ns = _source_signature(drums_path)
            if (
                int(data["version"]) != ACT_CACHE_VERSION
                or int(data["src_size"]) != size
                or int(data["src_mtime_ns"]) != mtime_ns
            ):
                return None
            return np.asarray(data["act"], dtype=np.float32)
    except Exception as exc:
        logger.warning("Ignoring unreadable ADTOF activation cache %s (%s)", cache_path, exc)
        return None


def _save_cached_act(drums_path: Path, act: np.ndarray, cache_name: str = ACT_CACHE_NAME) -> None:
    size, mtime_ns = _source_signature(drums_path)
    try:
        np.savez(
            drums_path.with_name(cache_name),
            act=act.astype(np.float32),
            version=ACT_CACHE_VERSION,
            src_size=size,
            src_mtime_ns=mtime_ns,
        )
    except OSError as exc:
        logger.warning("Could not write ADTOF activation cache (%s)", exc)


def run_adtof_on_drums(
    drums_wav: Path,
    thresholds: Optional[dict[str, float]] = None,
    device: str = "auto",
    use_cache: bool = True,
    cache_name: str = ACT_CACHE_NAME,
) -> Optional[AdtofOutput]:
    """Run ADTOF FrameRNN on an isolated drums stem and return per-class peaks plus frame activations.

    Activations are cached next to the stem (keyed by the stem's size and mtime) so Stage 3 reruns
    skip inference. Returns ``None`` if ``adtof_pytorch`` is unavailable or inference fails so Stage 3
    can fall back to pure DSP transcription.
    """
    drums_path = Path(drums_wav)
    if not drums_path.exists():
        logger.warning("ADTOF skipped: drums stem missing at %s", drums_path)
        return None

    try:
        import adtof_pytorch as adtof
    except Exception as exc:
        logger.warning("ADTOF-pytorch unavailable, using DSP fallback (%s)", exc)
        return None

    thresh_map = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        thresh_map.update(thresholds)

    act = _load_cached_act(drums_path, cache_name) if use_cache else None
    if act is not None:
        return AdtofOutput(peaks=_pick_peaks(adtof, act, thresh_map, "mix" if cache_name == MIX_ACT_CACHE_NAME else "drums"), act=act)

    try:
        import torch
    except Exception as exc:
        logger.warning("PyTorch unavailable for ADTOF, using DSP fallback (%s)", exc)
        return None

    # Apple Silicon CPU runs sequential GRU ~2.5x faster than MPS and avoids MPS cache pressure.
    if device == "auto":
        run_device = "cpu"
    elif device == "mps" and not torch.backends.mps.is_available():
        run_device = "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        run_device = "cpu"
    else:
        run_device = device

    model = None
    x = None
    try:
        n_bins = adtof.calculate_n_bins()
        model = adtof.create_frame_rnn_model(n_bins)
        model.eval()
        weights_path = adtof.get_default_weights_path()
        if weights_path and Path(weights_path).exists():
            model = adtof.load_pytorch_weights(model, str(weights_path), strict=False)
        model.to(run_device)

        # Suppress spurious macOS Accelerate float32 BLAS matmul warnings during STFT filtering.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            x = adtof.load_audio_for_model(str(drums_path))
        x = x.to(run_device)

        with torch.no_grad():
            act = model(x).detach().cpu().numpy()[0].astype(np.float32)  # [T, 5]

        if use_cache:
            _save_cached_act(drums_path, act, cache_name)
        return AdtofOutput(peaks=_pick_peaks(adtof, act, thresh_map, "mix" if cache_name == MIX_ACT_CACHE_NAME else "drums"), act=act)
    except Exception as exc:
        logger.warning("ADTOF inference failed, falling back to DSP (%s)", exc, exc_info=True)
        return None
    finally:
        del x, model
        gc.collect()
        try:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass


def run_adtof_on_mix(mix_audio: Path) -> Optional[AdtofOutput]:
    """ADTOF on the unseparated song: independent of Demucs/DrumSep artifacts, so it can veto stem-only hits."""
    return run_adtof_on_drums(mix_audio, cache_name=MIX_ACT_CACHE_NAME)
