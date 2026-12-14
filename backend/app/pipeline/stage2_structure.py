"""Stage 2: Beat/Downbeat tracking, BPM curve, Half-Time detection & bar-aligned structure."""

from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Callable, Optional

import librosa
import numpy as np
import scipy.ndimage
import scipy.signal
import soundfile as sf
import torch

from app.models.score import BeatPoint, ScoreMeta, SectionInfo
from app.pipeline.stage3_transcribe import swell_envelope_db

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

logger = logging.getLogger(__name__)


def _release_mps() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _load_mono_22k(path: Path) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(str(path), sr=22050, mono=True)
    return y.astype(np.float32), sr


BEAT_THIS_FPS = 50
DYNAMIC_LEVELS: tuple[str, ...] = ("p", "mp", "mf", "f", "ff", "fff")


def _refine_peak_times(times: np.ndarray, logits: np.ndarray, fps: int = BEAT_THIS_FPS) -> np.ndarray:
    """Sub-frame beat times by parabolic interpolation of the frame logits around each picked peak."""
    out = np.asarray(times, dtype=np.float64).copy()
    for i, t in enumerate(out):
        k = int(round(t * fps))
        if not 1 <= k < len(logits) - 1:
            continue
        y0, y1, y2 = float(logits[k - 1]), float(logits[k]), float(logits[k + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < -1e-6:
            out[i] = (k + float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))) / fps
    return out


def _snap_to_nearest(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if len(points) == 0 or len(targets) == 0:
        return np.asarray(points, dtype=np.float64)
    idx = np.clip(np.searchsorted(targets, points), 1, len(targets) - 1)
    left, right = targets[idx - 1], targets[idx]
    snapped = np.where(np.abs(points - left) <= np.abs(right - points), left, right)
    return np.unique(snapped)


def _estimate_snare_backbeat_period(snare_path: Path, beats: np.ndarray) -> Optional[float]:
    """Estimate median inter-snare-hit interval (sec) in active regions."""
    if len(beats) < 8:
        return None
    y, sr = _load_mono_22k(snare_path)
    sos_hi = librosa.effects.preemphasis(y)
    onset_env = librosa.onset.onset_strength(y=sos_hi, sr=sr, hop_length=256)
    peaks = librosa.util.peak_pick(
        onset_env,
        pre_max=6,
        post_max=6,
        pre_avg=12,
        post_avg=12,
        delta=float(np.percentile(onset_env, 82) * 0.45 + 1e-6),
        wait=12,
    )
    if len(peaks) < 6:
        return None
    times = librosa.frames_to_time(peaks, sr=sr, hop_length=256)
    diffs = np.diff(times)
    valid = diffs[(diffs > 0.25) & (diffs < 3.5)]
    if len(valid) < 4:
        return None
    return float(np.median(valid))


def _disambiguate_tempo(
    beats: np.ndarray,
    downbeats: np.ndarray,
    snare_path: Path,
    bpm_hint: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve 1x vs 2x tempo octave ambiguity using snare backbeat periodicity & user hint."""
    if len(beats) < 8:
        return beats, downbeats

    raw_beat_dur = float(np.median(np.diff(beats)))
    raw_bpm = 60.0 / max(raw_beat_dur, 1e-4)

    # Explicit user overrides
    if bpm_hint == "2x" and raw_bpm < 115.0:
        # Subdivide each beat interval into two
        mids = 0.5 * (beats[:-1] + beats[1:])
        new_beats = np.sort(np.concatenate([beats, mids]))
        return new_beats, downbeats

    should_halve = False
    if bpm_hint == "1x" and raw_bpm > 135.0:
        should_halve = True
    elif bpm_hint in (None, "auto") and raw_bpm > 148.0:
        snare_period = _estimate_snare_backbeat_period(snare_path, beats)
        # If snare hits roughly every >= 1.0s (e.g., ~1.38s for 86.5 BPM 2&4 backbeats)
        # then the ~173 BPM beat grid is double-time; halving yields ~86.5 BPM.
        if snare_period is None or snare_period > 0.95:
            should_halve = True

    if not should_halve:
        return beats, downbeats

    # Align parity to downbeats so downbeats stay on kept beats
    even_beats = beats[::2]
    odd_beats = beats[1::2]
    if len(downbeats) >= 2 and len(odd_beats) > 0:
        even_err = float(np.mean([np.min(np.abs(even_beats - db)) for db in downbeats]))
        odd_err = float(np.mean([np.min(np.abs(odd_beats - db)) for db in downbeats]))
        kept_beats = even_beats if even_err <= odd_err else odd_beats
    else:
        kept_beats = even_beats

    # Snap downbeats to kept beats; if downbeats were half-bar spaced (~2 beats of kept_beats), take every 2nd
    if len(downbeats) >= 3:
        db_intervals = np.diff(downbeats)
        kept_beat_dur = float(np.median(np.diff(kept_beats)))
        med_db_beats = float(np.median(db_intervals)) / max(kept_beat_dur, 1e-4)
        if med_db_beats < 2.6:
            downbeats = downbeats[::2]

    # Snap each downbeat to nearest kept beat
    snapped_dbs = []
    for db in downbeats:
        idx = int(np.argmin(np.abs(kept_beats - db)))
        snapped_dbs.append(float(kept_beats[idx]))
    downbeats = np.unique(np.array(snapped_dbs, dtype=np.float64))
    return kept_beats, downbeats


def _infer_beats_per_bar(beats: np.ndarray, downbeats: np.ndarray) -> int:
    if len(downbeats) < 2:
        return 4
    counts = []
    for i in range(len(downbeats) - 1):
        d0, d1 = downbeats[i], downbeats[i + 1]
        c = int(np.sum((beats >= d0 - 0.06) & (beats < d1 - 0.06)))
        if 2 <= c <= 7:
            counts.append(c)
    if not counts:
        return 4
    med = int(round(float(np.median(counts))))
    return med if med in (3, 4, 6) else 4


def _has_sustained_tempo_change(beats: np.ndarray, beat_dur_med: float) -> bool:
    """Return True if beats contain genuine sustained slower-tempo sections (e.g. 100 BPM vs 170 BPM)."""
    if len(beats) < 12 or beat_dur_med <= 1e-4:
        return False
    diffs = np.diff(beats)
    run = 0
    total_alt = 0
    for i, d in enumerate(diffs):
        if 1.32 * beat_dur_med < d < 2.60 * beat_dur_med:
            run += 1
        else:
            if run >= 6:
                seg = diffs[i - run : i]
                if float(np.std(seg) / max(float(np.mean(seg)), 1e-6)) < 0.12:
                    total_alt += run
            run = 0
    if run >= 6:
        seg = diffs[len(diffs) - run :]
        if float(np.std(seg) / max(float(np.mean(seg)), 1e-6)) < 0.12:
            total_alt += run
    return total_alt >= 8


def _clean_beat_grid(beats: np.ndarray, beat_dur_med: float) -> np.ndarray:
    """Select phase-consistent beat chain rejecting half-beat glitches and filling 1-2 beat gaps."""
    b = np.sort(np.asarray(beats, dtype=np.float64))
    if len(b) < 4 or beat_dur_med <= 1e-4:
        return b

    # Split across long silent breaks (> 3.3 beats) so each active span cleans independently
    split_points = [int(i) + 1 for i in np.flatnonzero(np.diff(b) > 3.30 * beat_dur_med)]
    segments = np.split(b, split_points) if split_points else [b]

    cleaned_all: list[float] = []
    for seg in segments:
        n = len(seg)
        if n < 4:
            cleaned_all.extend(float(x) for x in seg)
            continue

        dp = np.full(n, -1e9, dtype=np.float64)
        parent = np.full(n, -1, dtype=np.int64)
        for i in range(min(4, n)):
            dp[i] = 1.0

        for j in range(1, n):
            lo = max(0, j - 16)
            for i in range(lo, j):
                if dp[i] <= -1e8:
                    continue
                dt = float(seg[j] - seg[i])
                if dt < 0.72 * beat_dur_med or dt > 3.30 * beat_dur_med:
                    continue
                k = int(round(dt / beat_dur_med))
                if k < 1 or k > 3:
                    continue
                step_dur = dt / k
                rel_err = abs(step_dur - beat_dur_med) / beat_dur_med
                if rel_err > 0.22:
                    continue
                score = dp[i] + 1.0 - 10.0 * (rel_err ** 2) - 0.55 * (k - 1)
                if score > dp[j]:
                    dp[j] = score
                    parent[j] = i

        tail_start = max(0, n - 6)
        end_idx = int(np.argmax(dp[tail_start:])) + tail_start
        chain_idx: list[int] = []
        cur = end_idx
        while cur >= 0:
            chain_idx.append(cur)
            cur = int(parent[cur])
        chain_idx.reverse()
        kept = seg[chain_idx]
        if len(kept) == 0:
            continue

        cleaned_all.append(float(kept[0]))
        for i in range(1, len(kept)):
            dt = float(kept[i] - kept[i - 1])
            k = max(1, int(round(dt / beat_dur_med)))
            if k > 1:
                for m in range(1, k):
                    cleaned_all.append(cleaned_all[-1] + dt / k)
            cleaned_all.append(float(kept[i]))

    return np.asarray(cleaned_all, dtype=np.float64)


def _align_downbeats_viterbi(
    clean_beats: np.ndarray,
    raw_downbeats: np.ndarray,
    beats_per_bar: int,
    beat_dur_med: float,
) -> np.ndarray:
    """Decode phase-locked bar downbeats over cleaned beats via pure-NumPy Viterbi."""
    n = len(clean_beats)
    if n < beats_per_bar or beats_per_bar < 2:
        return raw_downbeats

    tol = 0.18 * beat_dur_med
    has_db = np.array(
        [
            bool(np.any(np.abs(raw_downbeats - float(t)) <= tol)) if len(raw_downbeats) else False
            for t in clean_beats
        ],
        dtype=bool,
    )

    dp = np.full((n, beats_per_bar), -1e9, dtype=np.float64)
    prev = np.zeros((n, beats_per_bar), dtype=np.int64)
    for p in range(beats_per_bar):
        if p == 0:
            dp[0, p] = 1.0 if has_db[0] else -0.35
        else:
            dp[0, p] = -0.25 if has_db[0] else 0.0

    for i in range(1, n):
        dt_b = float(clean_beats[i] - clean_beats[i - 1])
        is_long_break = dt_b > 3.3 * beat_dur_med
        step_beats = max(1, int(round(dt_b / beat_dur_med))) if dt_b > 1.8 * beat_dur_med else 1

        for p in range(beats_per_bar):
            if p == 0:
                emit = 1.0 if has_db[i] else -0.35
            else:
                emit = -0.25 if has_db[i] else 0.0

            best_s = -1e9
            best_q = 0
            for q in range(beats_per_bar):
                if is_long_break:
                    trans = 0.0
                elif p == (q + step_beats) % beats_per_bar:
                    trans = 0.0
                elif q == 0 and p == 0:
                    trans = -25.0
                else:
                    trans = -15.0
                s = dp[i - 1, q] + trans + emit
                if s > best_s:
                    best_s = s
                    best_q = q
            dp[i, p] = best_s
            prev[i, p] = best_q

    states = np.zeros(n, dtype=np.int64)
    states[n - 1] = int(np.argmax(dp[n - 1]))
    for i in range(n - 2, -1, -1):
        states[i] = prev[i + 1, states[i + 1]]

    decoded = clean_beats[states == 0]
    return decoded if len(decoded) >= 2 else raw_downbeats


def _reconstruct_bars(
    beats: np.ndarray,
    downbeats: np.ndarray,
    duration_sec: float,
    beats_per_bar: int,
) -> tuple[list[dict], int]:
    """Reconstruct complete bar grid from 0s to duration_sec aligned to tracked downbeats."""
    if len(beats) < 4:
        # Fallback uniform 120 BPM grid
        beat_dur = 0.5
        beats = np.arange(0.0, duration_sec, beat_dur)
        downbeats = beats[::beats_per_bar]

    beat_dur_med = float(np.median(np.diff(beats)))
    if not _has_sustained_tempo_change(beats, beat_dur_med):
        beats = _clean_beat_grid(beats, beat_dur_med)
        downbeats = _align_downbeats_viterbi(beats, downbeats, beats_per_bar, beat_dur_med)
        beat_dur_med = float(np.median(np.diff(beats))) if len(beats) >= 2 else beat_dur_med
    if len(downbeats) >= 2:
        raw_db_diffs = np.diff(downbeats)
        # Filter obvious double/missed outliers to get canonical bar duration
        approx_bar = beats_per_bar * beat_dur_med
        valid_db_diffs = raw_db_diffs[
            (raw_db_diffs > 0.65 * approx_bar) & (raw_db_diffs < 1.45 * approx_bar)
        ]
        bar_dur_med = float(np.median(valid_db_diffs)) if len(valid_db_diffs) else approx_bar
    else:
        bar_dur_med = beats_per_bar * beat_dur_med

    # Clean up tracked downbeats: merge overly close ones, fill large gaps
    dbs = sorted(float(x) for x in downbeats if 0.0 <= x < duration_sec - 0.15)
    if not dbs:
        dbs = [float(beats[0])]

    cleaned_dbs: list[float] = [dbs[0]]
    for d in dbs[1:]:
        gap = d - cleaned_dbs[-1]
        if gap < 0.58 * bar_dur_med:
            continue
        if gap > 1.60 * bar_dur_med:
            n_sub = max(2, int(round(gap / bar_dur_med)))
            step = gap / n_sub
            for k in range(1, n_sub):
                cleaned_dbs.append(cleaned_dbs[-1] + step)
        cleaned_dbs.append(d)

    # Prepend missing bars before first tracked downbeat if >= 0.85 bar duration
    anacrusis_beats = 0
    while cleaned_dbs[0] >= 0.88 * bar_dur_med:
        cleaned_dbs.insert(0, max(0.0, cleaned_dbs[0] - bar_dur_med))

    if cleaned_dbs[0] > 0.55 * beat_dur_med:
        anacrusis_beats = max(0, int(round(cleaned_dbs[0] / beat_dur_med)))

    # Append trailing bars until duration_sec
    tail_durs = np.diff(cleaned_dbs[-5:]) if len(cleaned_dbs) >= 3 else np.array([bar_dur_med])
    tail_bar_dur = float(np.median(tail_durs)) if len(tail_durs) else bar_dur_med
    while cleaned_dbs[-1] + tail_bar_dur < duration_sec - 0.30 * tail_bar_dur:
        cleaned_dbs.append(cleaned_dbs[-1] + tail_bar_dur)

    bar_frames: list[dict] = []
    n_bars = len(cleaned_dbs)
    for idx in range(n_bars):
        start_sec = float(cleaned_dbs[idx])
        if idx + 1 < n_bars:
            end_sec = float(cleaned_dbs[idx + 1])
        else:
            end_sec = float(min(duration_sec, start_sec + tail_bar_dur))
            if end_sec - start_sec < 0.35 * tail_bar_dur:
                # Merge tiny tail into previous bar
                if bar_frames:
                    bar_frames[-1]["end_sec"] = float(duration_sec)
                break

        # Extract or interpolate exact beats_per_bar beat_times inside this bar
        local_beats = [
            float(b) for b in beats if (start_sec - 0.08) <= b < (end_sec - 0.08)
        ]
        # Deduplicate closely spaced beats
        dedup_beats: list[float] = []
        for b in local_beats:
            if not dedup_beats or (b - dedup_beats[-1]) > 0.45 * beat_dur_med:
                dedup_beats.append(b)

        if len(dedup_beats) == beats_per_bar:
            beat_times = dedup_beats
            beat_times[0] = start_sec
        else:
            step = (end_sec - start_sec) / beats_per_bar
            beat_times = [start_sec + k * step for k in range(beats_per_bar)]

        dur = max(end_sec - start_sec, 0.2)
        local_bpm = 60.0 * beats_per_bar / dur
        bar_frames.append(
            {
                "bar": len(bar_frames) + 1,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "beat_times": beat_times,
                "local_bpm": float(local_bpm),
            }
        )

    # Smooth single-bar BPM jitter lightly while clamping unrealistic jumps
    bpms = np.array([b["local_bpm"] for b in bar_frames], dtype=np.float64)
    med_bpm = float(np.median(bpms))
    bpms = np.clip(bpms, med_bpm * 0.85, med_bpm * 1.15)
    smoothed_bpms = scipy.ndimage.median_filter(bpms, size=3, mode="nearest")
    for b, sb in zip(bar_frames, smoothed_bpms):
        b["local_bpm"] = round(float(sb), 1)

    return bar_frames, anacrusis_beats


def _compute_bar_activity_and_feel(
    bar_frames: list[dict],
    stems: dict[str, Path],
    beats_per_bar: int,
) -> None:
    """Annotate each bar with is_tacet, dynamics, feel (standard/half_time), and drum features."""
    y_drums, sr = _load_mono_22k(stems["drums"])
    y_kick, _ = _load_mono_22k(stems["kick"])
    y_snare, _ = _load_mono_22k(stems["snare"])
    y_toms, _ = _load_mono_22k(stems["toms"])
    y_hh, _ = _load_mono_22k(stems["hh"])
    y_ride, _ = _load_mono_22k(stems["ride"])
    y_crash, _ = _load_mono_22k(stems["crash"])

    # Band-limited snare onset envelope (5ms hop = 110 samples at 22050 Hz)
    hop = 110
    snare_hp = librosa.effects.preemphasis(y_snare)
    snare_env = librosa.onset.onset_strength(
        y=snare_hp,
        sr=sr,
        hop_length=hop,
        fmin=180.0,
        fmax=8000.0,
        n_mels=32,
        aggregate=np.mean,
    )

    rms_dbs: list[float] = []
    upper_dbs: list[float] = []
    beat_snare_energies: list[list[float]] = []

    step_20ms = max(1, int(0.020 * sr))
    for b in bar_frames:
        s0 = max(0, int(b["start_sec"] * sr))
        s1 = min(len(y_drums), int(b["end_sec"] * sr))
        seg = y_drums[s0:s1]
        rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) > 0 else 0.0
        rms_db = float(20.0 * np.log10(rms + 1e-9))
        rms_dbs.append(rms_db)
        b["drums_rms_db"] = rms_db

        # Per-stem energy ratios for segmentation and bleed validation
        def _seg_rms(arr: np.ndarray) -> float:
            sub = arr[s0:s1]
            return float(np.sqrt(np.mean(sub ** 2))) if len(sub) > 0 else 0.0

        b["hh_rms"] = _seg_rms(y_hh)
        b["ride_rms"] = _seg_rms(y_ride)
        b["crash_rms"] = _seg_rms(y_crash)
        b["snare_rms"] = _seg_rms(y_snare)
        b["toms_rms_db"] = float(20.0 * np.log10(_seg_rms(y_toms) + 1e-9))
        upper_db = float(20.0 * np.log10(max(b["snare_rms"], b["hh_rms"], b["ride_rms"], b["crash_rms"]) + 1e-9))
        b["upper_perc_db"] = upper_db
        upper_dbs.append(upper_db)

        kick_seg = y_kick[s0:s1]
        crests: list[float] = []
        for k_i in range(0, len(kick_seg) - step_20ms + 1, step_20ms):
            chunk = kick_seg[k_i : k_i + step_20ms]
            c_rms = float(np.sqrt(np.mean(chunk ** 2)))
            if c_rms > 0.025:
                crests.append(float(np.max(np.abs(chunk))) / c_rms)
        b["kick_crest"] = float(np.median(crests)) if crests else 0.0

        # Beat-window snare transient energy
        b_energies: list[float] = []
        for bt in b["beat_times"]:
            f0 = max(0, int((bt - 0.065) * sr / hop))
            f1 = min(len(snare_env), int((bt + 0.075) * sr / hop))
            val = float(np.max(snare_env[f0:f1])) if f1 > f0 else 0.0
            b_energies.append(val)
        beat_snare_energies.append(b_energies)

    rms_arr = np.array(rms_dbs, dtype=np.float64)
    non_silent = rms_arr[rms_arr > -58.0]
    active_p85 = float(np.percentile(non_silent, 85)) if len(non_silent) else -20.0
    tacet_thresh = max(-42.0, active_p85 - 20.0)

    upper_arr = np.array(upper_dbs, dtype=np.float64)
    upper_non_silent = upper_arr[upper_arr > -60.0]
    upper_active_p85 = float(np.percentile(upper_non_silent, 85)) if len(upper_non_silent) else -38.0
    upper_floor = max(-60.0, upper_active_p85 - 24.0)

    for b in bar_frames:
        b["is_tacet"] = bool(b["drums_rms_db"] < tacet_thresh)

    # Collapse single-bar isolated active blips inside long silent intros/outros unless very loud
    for i in range(1, len(bar_frames) - 1):
        if (
            not bar_frames[i]["is_tacet"]
            and bar_frames[i - 1]["is_tacet"]
            and bar_frames[i + 1]["is_tacet"]
            and bar_frames[i]["drums_rms_db"] < active_p85 - 10.0
        ):
            bar_frames[i]["is_tacet"] = True

    # Reject sustained low-only non-drum bleed (e.g., piano bass chords leaking into drums/kick)
    for i, b in enumerate(bar_frames):
        if b["is_tacet"]:
            continue
        if b["upper_perc_db"] < upper_floor and b["toms_rms_db"] < -42.0:
            tacet_before = i >= 2 and bar_frames[i - 1]["is_tacet"] and bar_frames[i - 2]["is_tacet"]
            tacet_after = (
                i <= len(bar_frames) - 3
                and bar_frames[i + 1]["is_tacet"]
                and bar_frames[i + 2]["is_tacet"]
            )
            if (tacet_before or tacet_after) and (b["upper_perc_db"] < -62.0 or b["kick_crest"] < 2.3):
                b["is_tacet"] = True

    # Preserve cymbal-swell (Crash Roll / Roll Cym) lead-in bars preceding active drum bars (causal filter)
    y_cym_raw = y_hh + y_crash + y_ride
    nyq = 0.5 * sr
    sos_cym = scipy.signal.butter(4, [1500.0 / nyq, min(10000.0 / nyq, 0.96)], btype="bandpass", output="sos")
    y_cym_f = scipy.signal.sosfilt(sos_cym, y_cym_raw).astype(np.float32)
    hop_cym = max(1, int(0.050 * sr))
    cym_env_db = swell_envelope_db(
        np.array(
            [
                20.0 * np.log10(float(np.sqrt(np.mean(y_cym_f[k : k + hop_cym] ** 2))) + 1e-9)
                for k in range(0, max(1, len(y_cym_f) - hop_cym + 1), hop_cym)
            ],
            dtype=np.float64,
        )
    )
    for i in range(len(bar_frames) - 1):
        b = bar_frames[i]
        b["has_cymbal_roll"] = False
        if not b["is_tacet"] or bar_frames[i + 1]["is_tacet"]:
            continue
        f_start = max(0, int(b["start_sec"] / 0.050))
        f_end = min(len(cym_env_db), int(max(b["start_sec"] + 0.3, b["end_sec"] - 0.04) / 0.050))
        if f_end - f_start < 14:
            continue
        for win_len in (14, 18, 22, 26, 28):
            w0 = max(f_start, f_end - win_len)
            seg = cym_env_db[w0:f_end]
            if len(seg) < 14:
                continue
            rise = float(seg[-1] - seg[0])
            if rise < 18.0 or float(seg[-1]) < -50.0:
                continue
            if float(seg[-4] - seg[0]) < 8.0 or float(seg[-4]) < -62.0:
                continue
            if float(np.max(np.diff(seg))) >= 12.0:
                continue
            pos_frac = float(np.mean(np.diff(seg) > -1.5))
            corr = float(np.corrcoef(np.arange(len(seg)), seg)[0, 1]) if np.std(seg) > 1e-3 else 0.0
            mid_rise = float(seg[len(seg) // 2] - seg[0])
            if pos_frac >= 0.72 and corr >= 0.88 and mid_rise >= 5.0:
                b["is_tacet"] = False
                b["has_cymbal_roll"] = True
                break
    if bar_frames:
        bar_frames[-1]["has_cymbal_roll"] = False

    active_indices = [i for i, b in enumerate(bar_frames) if not b["is_tacet"]]
    active_rms = np.array([bar_frames[i]["drums_rms_db"] for i in active_indices], dtype=np.float64)

    # Dynamics mapping across active bars
    if len(active_rms) > 0:
        p10, p25, p50, p80, p94 = np.percentile(active_rms, [10, 25, 50, 80, 94])
    else:
        p10 = p25 = p50 = p80 = p94 = -20.0

    for i, b in enumerate(bar_frames):
        if b["is_tacet"]:
            b["dynamics"] = "p"
            b["feel"] = "tacet"
            continue
        if b.get("has_cymbal_roll"):
            b["dynamics"] = "mp"
            continue
        db = b["drums_rms_db"]
        if db >= p94:
            b["dynamics"] = "fff"
        elif db >= p80:
            b["dynamics"] = "ff"
        elif db >= p50:
            b["dynamics"] = "f"
        elif db >= p25:
            b["dynamics"] = "mf"
        elif db >= p10:
            b["dynamics"] = "mp"
        else:
            b["dynamics"] = "p"

    # Half-Time vs Standard backbeat classification on 4/4 active bars
    active_snare_peaks = [max(beat_snare_energies[i]) for i in active_indices if beat_snare_energies[i]]
    snare_ref = float(np.median(active_snare_peaks)) if active_snare_peaks else 1.0

    raw_feels: list[str] = []
    for i, b in enumerate(bar_frames):
        if b["is_tacet"]:
            raw_feels.append("tacet")
            continue
        if beats_per_bar != 4 or len(beat_snare_energies[i]) < 4:
            raw_feels.append("standard")
            continue
        e = beat_snare_energies[i]
        # Beat 3 (index 2) vs Beats 2 & 4 (indices 1 & 3)
        b3 = e[2]
        b24_max = max(e[1], e[3])
        if b3 > 1.70 * max(b24_max, 1e-6) and b3 > 0.25 * snare_ref:
            raw_feels.append("half_time")
        else:
            raw_feels.append("standard")

    # 3-bar smoothing over active bars only (preserve >= 2 bar runs)
    smoothed_feels = list(raw_feels)
    for i in range(1, len(raw_feels) - 1):
        if raw_feels[i] == "tacet":
            continue
        prev_f, cur_f, next_f = raw_feels[i - 1], raw_feels[i], raw_feels[i + 1]
        if prev_f != "tacet" and next_f != "tacet" and prev_f == next_f and cur_f != prev_f:
            smoothed_feels[i] = prev_f

    for b, f in zip(bar_frames, smoothed_feels):
        b["feel"] = f


def _section_letter(idx: int) -> str:
    """Return Excel-style section code (A..Z, AA, AB...) without wrap-around duplicates."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if idx < len(letters):
        return letters[idx]
    return letters[idx // len(letters) - 1] + letters[idx % len(letters)]


def _segment_song_structure(
    audio_path: Path,
    bar_frames: list[dict],
) -> list[SectionInfo]:
    """Detect downbeat-aligned structural boundaries using mix features + drum regimes."""
    y_mix, sr = _load_mono_22k(audio_path)
    n_bars = len(bar_frames)
    if n_bars == 0:
        return []

    med_bar_dur = float(np.median([max(0.2, b["end_sec"] - b["start_sec"]) for b in bar_frames]))
    L = min(max(3, min(8, int(round(8.5 / max(med_bar_dur, 0.5))))), max(1, n_bars // 4))
    min_sec_bars = max(3, int(round(9.5 / max(med_bar_dur, 0.5))))
    persist_bars = max(2, min_sec_bars // 2)

    active_cym_dbs = [
        float(20.0 * np.log10(max(b["hh_rms"], b["ride_rms"], b["crash_rms"]) + 1e-9))
        for b in bar_frames
        if not b["is_tacet"]
    ]
    cym_p85_db = float(np.percentile(active_cym_dbs, 85)) if active_cym_dbs else -40.0

    # Compute bar-synchronized harmonic & timbral features
    chroma = librosa.feature.chroma_cens(y=y_mix, sr=sr, hop_length=512)
    mfcc = librosa.feature.mfcc(y=y_mix, sr=sr, n_mfcc=12, hop_length=512)
    contrast = librosa.feature.spectral_contrast(y=y_mix, sr=sr, hop_length=512)

    bar_vecs: list[np.ndarray] = []
    cymbal_modes: list[str] = []
    for b in bar_frames:
        f0 = max(0, librosa.time_to_frames(b["start_sec"], sr=sr, hop_length=512))
        f1 = max(f0 + 1, librosa.time_to_frames(b["end_sec"], sr=sr, hop_length=512))
        c_vec = np.mean(chroma[:, f0:f1], axis=1)
        m_vec = np.mean(mfcc[:, f0:f1], axis=1)
        s_vec = np.mean(contrast[:, f0:f1], axis=1)
        d_vec = np.array(
            [
                b["drums_rms_db"] / 20.0,
                1.0 if b["feel"] == "half_time" else 0.0,
                b["ride_rms"] / (b["hh_rms"] + b["ride_rms"] + 1e-6),
                b["crash_rms"] / (b["hh_rms"] + b["ride_rms"] + b["crash_rms"] + 1e-6),
            ],
            dtype=np.float64,
        )
        bar_vecs.append(np.concatenate([c_vec, m_vec, s_vec, d_vec]))

        ride_db = float(20.0 * np.log10(b["ride_rms"] + 1e-9))
        if b["is_tacet"]:
            cymbal_modes.append("tacet")
        elif b["crash_rms"] > 1.15 * max(b["hh_rms"], b["ride_rms"]) and b["crash_rms"] > 0.02:
            cymbal_modes.append("crash")
        elif b["ride_rms"] > 1.35 * b["hh_rms"] and ride_db > (cym_p85_db - 18.0):
            cymbal_modes.append("ride")
        else:
            cymbal_modes.append("hh")

    X = np.vstack(bar_vecs)
    X = (X - np.mean(X, axis=0, keepdims=True)) / (np.std(X, axis=0, keepdims=True) + 1e-6)
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    Xn = X / norms
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        ssm = Xn @ Xn.T

    # Time-scaled checkerboard novelty (~8.5s half-width)
    novelty = np.zeros(n_bars, dtype=np.float64)
    if L >= 1 and n_bars >= 2 * L + 1:
        kern = np.ones((2 * L, 2 * L), dtype=np.float64)
        kern[:L, L:] = -1.0
        kern[L:, :L] = -1.0
        # Gaussian taper
        idx_k = np.arange(2 * L) - (L - 0.5)
        gx, gy = np.meshgrid(idx_k, idx_k)
        gauss = np.exp(-(gx ** 2 + gy ** 2) / (2.0 * (L * 0.75) ** 2))
        kern *= gauss
        for i in range(L, n_bars - L):
            patch = ssm[i - L : i + L, i - L : i + L]
            novelty[i] = float(np.sum(patch * kern))
        novelty = np.maximum(0.0, novelty)

    boundaries: set[int] = {0}

    # 1. Mandatory tacet <-> active transitions
    for i in range(1, n_bars):
        if bar_frames[i]["is_tacet"] != bar_frames[i - 1]["is_tacet"]:
            boundaries.add(i)

    # 2. Sustained feel transitions (half_time <-> standard)
    for i in range(1, n_bars):
        f_prev, f_cur = bar_frames[i - 1]["feel"], bar_frames[i]["feel"]
        if "tacet" not in (f_prev, f_cur) and f_prev != f_cur:
            if i + persist_bars <= n_bars and all(
                bar_frames[i + k]["feel"] == f_cur for k in range(persist_bars)
            ):
                if all(abs(i - b) >= min_sec_bars for b in boundaries):
                    boundaries.add(i)

    # 3. Cymbal regime shifts (hh <-> ride <-> crash wash) that persist across musical phrases
    for i in range(1, n_bars):
        if (
            cymbal_modes[i] != "tacet"
            and cymbal_modes[i - 1] != "tacet"
            and cymbal_modes[i] != cymbal_modes[i - 1]
            and i + persist_bars <= n_bars
            and all(cymbal_modes[i + k] == cymbal_modes[i] for k in range(persist_bars))
        ):
            if all(abs(i - b) >= min_sec_bars for b in boundaries):
                boundaries.add(i)

    # 4. Acoustic novelty peaks ranked by prominence respecting minimum section duration
    if np.max(novelty) > 0:
        thresh = float(np.mean(novelty) + 0.65 * np.std(novelty))
        peaks = librosa.util.peak_pick(
            novelty,
            pre_max=max(2, L // 2),
            post_max=max(2, L // 2),
            pre_avg=max(3, L),
            post_avg=max(3, L),
            delta=thresh * 0.35,
            wait=min_sec_bars,
        )
        ranked_peaks = sorted(
            (int(p) for p in peaks if novelty[int(p)] >= thresh),
            key=lambda p: float(novelty[p]),
            reverse=True,
        )
        for p in ranked_peaks:
            if all(abs(p - b) >= min_sec_bars for b in boundaries):
                boundaries.add(p)

    sorted_b = sorted(boundaries)
    # Build raw section spans
    spans: list[tuple[int, int]] = []
    for idx, start_idx in enumerate(sorted_b):
        end_idx = (sorted_b[idx + 1] - 1) if (idx + 1 < len(sorted_b)) else (n_bars - 1)
        if end_idx >= start_idx:
            spans.append((start_idx, end_idx))

    # Label sections cleanly
    letter_idx = 0
    sections: list[SectionInfo] = []

    for s_idx, (i0, i1) in enumerate(spans):
        sub_bars = bar_frames[i0 : i1 + 1]
        is_all_tacet = all(b["is_tacet"] for b in sub_bars)
        is_first = s_idx == 0
        is_last = s_idx == len(spans) - 1

        if is_first and is_all_tacet:
            code = "Intro"
            name = "前奏 (無鼓)"
        elif is_last and is_all_tacet:
            code = "Outro"
            name = "尾奏淡出 (無鼓)"
        elif is_all_tacet:
            code = "Break"
            name = "休止過渡段 (無鼓)"
        else:
            code = _section_letter(letter_idx)
            letter_idx += 1
            feels = [b["feel"] for b in sub_bars if not b["is_tacet"]]
            dom_feel = max(set(feels), key=feels.count) if feels else "standard"
            avg_rms_db = float(np.mean([b["drums_rms_db"] for b in sub_bars]))
            if dom_feel == "half_time":
                name = "半拍空間感段落 (Half-Time)"
            elif avg_rms_db >= np.percentile([b["drums_rms_db"] for b in bar_frames if not b["is_tacet"]], 75):
                name = "高能量強奏段"
            else:
                name = "主律動搖滾段"

        # If trailing Outro is only tacet, check if immediately preceding 1-bar section is final crash hit
        feels_all = [b["feel"] for b in sub_bars if not b["is_tacet"]]
        dom_feel = "tacet" if is_all_tacet else (max(set(feels_all), key=feels_all.count) if feels_all else "standard")
        avg_bpm = round(float(np.mean([b["local_bpm"] for b in sub_bars])), 1)
        dyn_list = [b["dynamics"] for b in sub_bars]
        dyn_str = dyn_list[0] if dyn_list[0] == dyn_list[-1] else f"{dyn_list[0]} → {dyn_list[-1]}"

        sec = SectionInfo(
            id=f"sec_{s_idx + 1}",
            code=code,
            name=name,
            start_bar=bar_frames[i0]["bar"],
            end_bar=bar_frames[i1]["bar"],
            start_sec=round(bar_frames[i0]["start_sec"], 3),
            end_sec=round(bar_frames[i1]["end_sec"], 3),
            avg_bpm=avg_bpm,
            feel=dom_feel,
            dynamics=dyn_str,
            primary_cymbal="Tacet (無鼓)" if is_all_tacet else "待辨識",
            note="",
        )
        sections.append(sec)
        for b in sub_bars:
            b["section_code"] = code

    return sections


def _smooth_bar_dynamics(bar_frames: list[dict], sections: list[SectionInfo]) -> None:
    """Median-smooth per-bar dynamics inside each section so marks follow the music, not bar-to-bar RMS noise."""
    for sec in sections:
        idxs = [
            i
            for i, b in enumerate(bar_frames)
            if sec.start_bar <= b["bar"] <= sec.end_bar and not b["is_tacet"] and not b.get("has_cymbal_roll")
        ]
        if len(idxs) >= 3:
            levels = np.array([DYNAMIC_LEVELS.index(bar_frames[i]["dynamics"]) for i in idxs])
            smoothed = scipy.ndimage.median_filter(levels, size=5, mode="nearest")
            for i, lv in zip(idxs, smoothed):
                bar_frames[i]["dynamics"] = DYNAMIC_LEVELS[int(lv)]
        sec_bars = [b for b in bar_frames if sec.start_bar <= b["bar"] <= sec.end_bar]
        if sec_bars:
            d0, d1 = sec_bars[0]["dynamics"], sec_bars[-1]["dynamics"]
            sec.dynamics = d0 if d0 == d1 else f"{d0} → {d1}"


def _load_for_beat_this(audio_path: Path) -> tuple[np.ndarray, int]:
    """BeatThis' loader (torchaudio/soundfile/madmom) cannot read AAC (.m4a) here; fall back to librosa
    (audioread/ffmpeg), as Stage 1 does, so uploads in any accepted format reach Stage 3."""
    from beat_this.preprocessing import load_audio

    try:
        return load_audio(str(audio_path))
    except RuntimeError:
        y, sr = librosa.load(str(audio_path), sr=None, mono=False, dtype=np.float64)
        return (y.T if y.ndim == 2 else y), int(sr)


def _track_beats(audio_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """BeatThis frame logits -> minimal peak picking -> sub-frame parabolic refinement."""
    from beat_this.inference import Audio2Frames
    from beat_this.model.postprocessor import Postprocessor

    signal, sr = _load_for_beat_this(audio_path)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        frames = Audio2Frames(checkpoint_path="final0", device=device)
        beat_logits, downbeat_logits = frames(signal, sr)
    except Exception as exc:
        logger.warning("BeatThis MPS inference fell back to CPU (%s)", exc)
        _release_mps()
        frames = Audio2Frames(checkpoint_path="final0", device="cpu")
        beat_logits, downbeat_logits = frames(signal, sr)

    beats, downbeats = Postprocessor(type="minimal", fps=BEAT_THIS_FPS)(beat_logits, downbeat_logits)
    logits_np = beat_logits.float().cpu().numpy()
    del frames, beat_logits, downbeat_logits
    _release_mps()

    refined = _refine_peak_times(np.asarray(beats, dtype=np.float64), logits_np)
    return refined, _snap_to_nearest(np.asarray(downbeats, dtype=np.float64), refined)


def build_beat_points(bar_frames: list[dict]) -> list[BeatPoint]:
    return [
        BeatPoint(
            bar=b["bar"],
            beat=beat_idx,
            time_sec=round(float(t), 4),
            is_downbeat=(beat_idx == 1),
            local_bpm=b["local_bpm"],
        )
        for b in bar_frames
        for beat_idx, t in enumerate(b["beat_times"], start=1)
    ]


def sync_section_times(sections: list[SectionInfo], bar_frames: list[dict]) -> None:
    """Re-derive section boundaries after the bar grid moved (Stage 3 phase alignment)."""
    by_bar = {b["bar"]: b for b in bar_frames}
    for sec in sections:
        if sec.start_bar in by_bar and sec.end_bar in by_bar:
            sec.start_sec = round(max(0.0, by_bar[sec.start_bar]["start_sec"]), 3)
            sec.end_sec = round(by_bar[sec.end_bar]["end_sec"], 3)


def analyze_structure(
    audio_path: Path,
    stems: dict[str, Path],
    title: Optional[str] = None,
    bpm_hint: Optional[str] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> tuple[ScoreMeta, list[BeatPoint], list[SectionInfo], list[dict]]:
    """Run BeatThis beat/downbeat tracking, BPM curve, Half-Time detection & structural segmentation."""
    audio_path = Path(audio_path)
    duration_sec = float(librosa.get_duration(path=str(audio_path)))

    if progress_cb:
        progress_cb("Stage 2: 正在追蹤全曲節拍與第 1 拍 (BeatThis)...", 0.15)

    beats, downbeats = _track_beats(audio_path)

    if progress_cb:
        progress_cb("Stage 2: 正在校正拍速與重建完整小節網格...", 0.5)

    beats, downbeats = _disambiguate_tempo(beats, downbeats, stems["snare"], bpm_hint=bpm_hint)
    beats_per_bar = _infer_beats_per_bar(beats, downbeats)
    bar_frames, anacrusis_beats = _reconstruct_bars(beats, downbeats, duration_sec, beats_per_bar)

    if progress_cb:
        progress_cb("Stage 2: 正在分析有鼓段落、Half-Time 半拍感與曲式結構...", 0.75)

    _compute_bar_activity_and_feel(bar_frames, stems, beats_per_bar)
    sections = _segment_song_structure(audio_path, bar_frames)
    _smooth_bar_dynamics(bar_frames, sections)

    beat_points = build_beat_points(bar_frames)

    bpms = [b["local_bpm"] for b in bar_frames]
    active_bpms = [b["local_bpm"] for b in bar_frames if not b["is_tacet"]] or bpms
    primary_bpm = round(float(np.median(active_bpms)), 1)
    double_time_bpm = round(primary_bpm * 2.0, 1)
    bpm_min = round(float(np.min(active_bpms)), 1)
    bpm_max = round(float(np.max(active_bpms)), 1)
    active_bars_count = sum(1 for b in bar_frames if not b["is_tacet"])

    meta = ScoreMeta(
        title=title or audio_path.stem,
        source_file=audio_path.name,
        duration_sec=round(duration_sec, 2),
        time_signature=f"{beats_per_bar}/4",
        beats_per_bar=beats_per_bar,
        primary_bpm=primary_bpm,
        double_time_bpm=double_time_bpm,
        bpm_range=(bpm_min, bpm_max),
        total_bars=len(bar_frames),
        active_drum_bars=active_bars_count,
        anacrusis_beats=anacrusis_beats,
        models_used={
            "separator_mix": "htdemucs_ft.yaml",
            "separator_drums": "MDX23C-DrumSep-aufr33-jarredou.ckpt",
            "beat_tracker": "CPJKU/beat_this (final0)",
        },
    )

    if progress_cb:
        progress_cb(
            f"Stage 2 完成：偵測 {meta.total_bars} 小節 ({meta.active_drum_bars} 演奏小節), 主速度 {primary_bpm} BPM",
            1.0,
        )
    return meta, beat_points, sections, bar_frames
