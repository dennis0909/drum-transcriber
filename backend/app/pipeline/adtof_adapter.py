"""Adapter wrapping ADTOF-pytorch FrameRNN neural drum transcription for Stage 3."""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ADTOF LABELS_5 order: [35 (BD), 38 (SD), 47 (TT), 42 (HH), 49 (CY)]
ADTOF_CLASS_ORDER: tuple[str, ...] = ("kick", "snare", "toms", "hh", "cymbals")

DEFAULT_THRESHOLDS: dict[str, float] = {
    "kick": 0.22,
    "snare": 0.22,
    "toms": 0.28,
    "hh": 0.21,
    "cymbals": 0.24,
}

MIN_WAIT_SEC: dict[str, float] = {
    "kick": 0.065,
    "snare": 0.055,
    "hh": 0.055,
    "toms": 0.060,
    "cymbals": 0.095,
}


def _dedup_peaks_by_wait(
    times_sec: list[float],
    probs: np.ndarray,
    fps: int,
    min_wait_sec: float,
) -> list[tuple[float, float]]:
    """Enforce minimum wait time between peaks, keeping the higher-probability peak."""
    n_frames = len(probs)
    if n_frames == 0:
        return []

    kept: list[tuple[float, float]] = []
    for t in sorted(times_sec):
        idx = int(np.clip(round(t * fps), 0, n_frames - 1))
        prob = float(probs[idx])
        if kept and (t - kept[-1][0]) < min_wait_sec:
            if prob > kept[-1][1]:
                kept[-1] = (float(t), prob)
            continue
        kept.append((float(t), prob))
    return kept


def run_adtof_on_drums(
    drums_wav: Path,
    thresholds: Optional[dict[str, float]] = None,
    device: str = "auto",
) -> Optional[dict[str, list[tuple[float, float]]]]:
    """Run ADTOF FrameRNN on an isolated drums stem and return per-class (time_sec, prob) peaks.

    Returns ``None`` if ``adtof_pytorch`` is not available or inference fails so Stage 3
    can seamlessly fall back to pure DSP transcription.
    """
    drums_path = Path(drums_wav)
    if not drums_path.exists():
        logger.warning("ADTOF skipped: drums stem missing at %s", drums_path)
        return None

    try:
        import adtof_pytorch as adtof
        import torch
    except Exception as exc:
        logger.warning("ADTOF-pytorch unavailable, using DSP fallback (%s)", exc)
        return None

    thresh_map = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        thresh_map.update(thresholds)

    # Apple Silicon CPU runs sequential GRU ~2.5x faster than MPS and avoids MPS cache pressure.
    if device == "auto":
        run_device = "cpu"
    elif device == "mps" and not torch.backends.mps.is_available():
        run_device = "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        run_device = "cpu"
    else:
        run_device = device

    fps = 100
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
            pred = model(x).detach().cpu().numpy()  # [1, T, 5]

        thresh_vec = [float(thresh_map[name]) for name in ADTOF_CLASS_ORDER]
        picker = adtof.PeakPicker(thresholds=thresh_vec, fps=fps)
        picked_dict = picker.pick(pred, labels=adtof.LABELS_5, label_offset=0)[0]

        activations = pred[0]  # [T, 5]
        out: dict[str, list[tuple[float, float]]] = {}
        for col_idx, (class_name, midi_code) in enumerate(zip(ADTOF_CLASS_ORDER, adtof.LABELS_5)):
            raw_times = picked_dict.get(int(midi_code), [])
            out[class_name] = _dedup_peaks_by_wait(
                raw_times,
                activations[:, col_idx],
                fps=fps,
                min_wait_sec=MIN_WAIT_SEC[class_name],
            )
        return out
    except Exception as exc:
        logger.warning("ADTOF inference failed, falling back to DSP (%s)", exc, exc_info=True)
        return None
    finally:
        del x, model
        gc.collect()
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
