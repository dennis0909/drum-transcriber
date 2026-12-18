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
from sklearn.cluster import AgglomerativeClustering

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
    """Protect a sustained change in either direction from global grid repair."""
    if len(beats) < 12 or beat_dur_med <= 1e-4:
        return False
    diffs = np.diff(beats)
    # A tracker switching from quarters to eighths (exactly twice the
    # pulse) must not disable grid repair for the entire song.
    for start in range(len(diffs)-7):
        window = diffs[start:start+8]
        if ((np.all(window < .82*beat_dur_med) or np.all(window > 1.20*beat_dur_med))
                and .40*beat_dur_med < np.mean(window) < 2.6*beat_dur_med
                and abs(np.mean(window)/beat_dur_med-.5) > .045
                and np.std(window) < .09*np.mean(window)):
            return True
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


def _clean_beats_and_downbeats_joint(
    beats: np.ndarray,
    raw_downbeats: np.ndarray,
    beats_per_bar: int,
    beat_dur_med: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Jointly clean beat chain and decode bar-phase-locked downbeats via (beat_idx, phase) DP."""
    b = np.sort(np.asarray(beats, dtype=np.float64))
    if len(b) < max(4, beats_per_bar) or beat_dur_med <= 1e-4 or beats_per_bar < 2:
        return b, raw_downbeats

    tol_db = 0.14 * beat_dur_med
    has_db_all = (
        np.array([bool(np.any(np.abs(raw_downbeats - float(t)) <= tol_db)) for t in b], dtype=bool)
        if len(raw_downbeats)
        else np.zeros(len(b), dtype=bool)
    )

    split_points = [int(i) + 1 for i in np.flatnonzero(np.diff(b) > 3.30 * beat_dur_med)]
    segments = np.split(b, split_points) if split_points else [b]
    db_segs = np.split(has_db_all, split_points) if split_points else [has_db_all]

    def emit_score(p: int, is_db: bool) -> float:
        if p == 0:
            return 1.0 if is_db else -0.35
        return -0.25 if is_db else 0.0

    cleaned_beats: list[float] = []
    cleaned_dbs: list[float] = []

    for seg, seg_db in zip(segments, db_segs):
        n = len(seg)
        if n < 4:
            cleaned_beats.extend(float(x) for x in seg)
            cleaned_dbs.extend(float(x) for x, d in zip(seg, seg_db) if d)
            continue

        dp = np.full((n, beats_per_bar), -1e9, dtype=np.float64)
        prev_i = np.full((n, beats_per_bar), -1, dtype=np.int64)
        prev_q = np.full((n, beats_per_bar), -1, dtype=np.int64)
        prev_k = np.ones((n, beats_per_bar), dtype=np.int64)

        for i in range(min(4, n)):
            for p in range(beats_per_bar):
                dp[i, p] = 1.0 + emit_score(p, bool(seg_db[i]))

        for j in range(1, n):
            lo = max(0, j - 16)
            emits = [emit_score(p, bool(seg_db[j])) for p in range(beats_per_bar)]
            for i in range(lo, j):
                dt = float(seg[j] - seg[i])
                if dt < 0.72 * beat_dur_med or dt > 3.30 * beat_dur_med:
                    continue
                ratio = dt / beat_dur_med
                cand_ks = sorted({k for k in (int(np.floor(ratio)), int(np.ceil(ratio))) if 1 <= k <= 3})
                for k in cand_ks:
                    step_dur = dt / k
                    rel_err = abs(step_dur - beat_dur_med) / beat_dur_med
                    if k == 1 and rel_err > 0.22:
                        continue
                    if k >= 2 and rel_err > 0.26:
                        continue
                    beat_err = abs(ratio - k)
                    trans_cost = (
                        -10.0 * (rel_err ** 2)
                        - (6.0 * (beat_err ** 2) if k >= 2 else 0.0)
                        - 0.55 * (k - 1)
                    )
                    for q in range(beats_per_bar):
                        if dp[i, q] <= -1e8:
                            continue
                        p = (q + k) % beats_per_bar
                        s = dp[i, q] + 1.0 + emits[p] + trans_cost
                        if s > dp[j, p]:
                            dp[j, p] = s
                            prev_i[j, p] = i
                            prev_q[j, p] = q
                            prev_k[j, p] = k

        tail_start = max(0, n - 6)
        tail_slice = dp[tail_start:]
        if float(np.max(tail_slice)) > -1e8:
            flat_best = int(np.argmax(tail_slice))
            end_i = tail_start + flat_best // beats_per_bar
            end_p = flat_best % beats_per_bar
        else:
            flat_best = int(np.argmax(dp))
            end_i = flat_best // beats_per_bar
            end_p = flat_best % beats_per_bar

        chain: list[tuple[int, int, int]] = []
        ci, cp = end_i, end_p
        while ci >= 0:
            ck = int(prev_k[ci, cp])
            chain.append((ci, cp, ck))
            ni, nq = int(prev_i[ci, cp]), int(prev_q[ci, cp])
            ci, cp = ni, nq
        chain.reverse()
        if not chain:
            continue

        i0, p0, _ = chain[0]
        cleaned_beats.append(float(seg[i0]))
        if p0 == 0:
            cleaned_dbs.append(float(seg[i0]))
        for idx_c in range(1, len(chain)):
            i_prev, p_prev, _ = chain[idx_c - 1]
            i_cur, p_cur, k = chain[idx_c]
            t_prev, t_cur = float(seg[i_prev]), float(seg[i_cur])
            dt = t_cur - t_prev
            if k > 1:
                for m in range(1, k):
                    t_m = t_prev + dt * (m / k)
                    p_m = (p_prev + m) % beats_per_bar
                    cleaned_beats.append(t_m)
                    if p_m == 0:
                        cleaned_dbs.append(t_m)
            cleaned_beats.append(t_cur)
            if p_cur == 0:
                cleaned_dbs.append(t_cur)

    b_out = np.asarray(cleaned_beats, dtype=np.float64)
    db_out = np.asarray(cleaned_dbs, dtype=np.float64)
    if len(db_out) < 2:
        return b_out, _align_downbeats_viterbi(b_out, raw_downbeats, beats_per_bar, beat_dur_med)
    return b_out, db_out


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
        beats, downbeats = _clean_beats_and_downbeats_joint(beats, downbeats, beats_per_bar, beat_dur_med)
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

    # If the tracker repeatedly flips to half the pulse, long downbeat
    # intervals are ambiguous. Keep the canonical subdivision in that case.
    # Ordinary changes (including 1.5x) never need this exception.
    ratios = np.diff(dbs) / bar_dur_med
    half_rate = np.abs(ratios - 2.0) < .09
    octave_ambiguity = np.any(half_rate[1:] & half_rate[:-1])
    cleaned_dbs: list[float] = [dbs[0]]
    for d in dbs[1:]:
        gap = d - cleaned_dbs[-1]
        if gap < .58*bar_dur_med or (gap > 1.60*bar_dur_med and not octave_ambiguity):
            # A whole measure supported by the right number of evenly spaced
            # beats is stronger evidence than a song-wide duration threshold.
            local = beats[(beats>=cleaned_dbs[-1]-.04) & (beats<d-.04)]
            if (len(local)==beats_per_bar and abs(local[0]-cleaned_dbs[-1]) < .04
                    and np.std(np.diff(np.append(local,d))) < .10*gap/beats_per_bar):
                cleaned_dbs.append(d)
                continue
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

    # Smooth isolated tracking errors for segmentation only. Preserve real plateaus.
    bpms = np.array([b["local_bpm"] for b in bar_frames], dtype=np.float64)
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


_ROLE_ZH: dict[str, str] = {
    "Intro": "前奏",
    "Verse": "主歌",
    "Pre-Chorus": "導歌",
    "Chorus": "副歌",
    "Bridge": "橋段",
    "Interlude": "間奏",
    "Break": "過門休止",
    "Outro": "尾奏",
}

_FIXED_SECTION_ROLES = frozenset({"Intro", "Break", "Outro"})


def _zscore_active(arr: np.ndarray, active_idx: list[int]) -> np.ndarray:
    """Standardize array rows relative to active drum bars."""
    sub = arr[active_idx]
    mu = np.mean(sub, axis=0, keepdims=True)
    sd = np.std(sub, axis=0, keepdims=True) + 1e-6
    return (arr - mu) / sd


def _checkerboard_novelty(ssm: np.ndarray, half_win: int) -> np.ndarray:
    """Compute Gaussian-tapered Foote checkerboard novelty along a self-similarity matrix diagonal."""
    n = ssm.shape[0]
    nov = np.zeros(n, dtype=np.float64)
    if half_win < 1 or n < 2 * half_win + 1:
        return nov
    kern = np.ones((2 * half_win, 2 * half_win), dtype=np.float64)
    kern[:half_win, half_win:] = -1.0
    kern[half_win:, :half_win] = -1.0
    idx_k = np.arange(2 * half_win) - (half_win - 0.5)
    gx, gy = np.meshgrid(idx_k, idx_k)
    kern *= np.exp(-(gx ** 2 + gy ** 2) / (2.0 * (half_win * 0.75) ** 2))
    for i in range(half_win, n - half_win):
        nov[i] = float(np.sum(ssm[i - half_win : i + half_win, i - half_win : i + half_win] * kern))
    return np.maximum(0.0, nov)


def _chroma_seq_similarity(ca: np.ndarray, cb: np.ndarray) -> float:
    """Best sliding-window bar-by-bar centered-chroma cosine similarity between two segments."""
    short_c, long_c = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
    w = len(short_c)
    if w < 2:
        ma = np.mean(ca, axis=0)
        mb = np.mean(cb, axis=0)
        denom = float(np.linalg.norm(ma) * np.linalg.norm(mb)) + 1e-8
        return max(0.0, float(np.dot(ma, mb) / denom))

    best = -1.0
    for off in range(len(long_c) - w + 1):
        val = float(np.mean(np.sum(short_c * long_c[off : off + w], axis=1)))
        if val > best:
            best = val
    max_sh = 2 if w >= 6 else (1 if w >= 4 else 0)
    for sh in range(1, max_sh + 1):
        damp = 0.96 ** sh
        v1 = float(np.mean(np.sum(short_c[sh:] * long_c[: w - sh], axis=1))) * damp
        v2 = float(np.mean(np.sum(short_c[: w - sh] * long_c[sh:w], axis=1))) * damp
        if v1 > best:
            best = v1
        if v2 > best:
            best = v2
    return max(0.0, best)


def _resolve_vocals_path(stems: Optional[dict[str, Path]]) -> Optional[Path]:
    """Locate isolated vocals WAV from stems mapping or sibling Stage 1 / Stage 1C directories."""
    if not stems:
        return None
    if stems.get("vocals") and Path(stems["vocals"]).exists():
        return Path(stems["vocals"])
    if stems.get("no_drums"):
        stems_dir = Path(stems["no_drums"]).parent
        for cand in (stems_dir / "vocals.wav", stems_dir / "instruments" / "vocals.wav"):
            if cand.exists():
                return cand
    return None


def _compute_vocal_activity(
    voc_path: Optional[Path],
    bar_frames: list[dict],
    sr: int,
    active_idx: list[int],
) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-bar vocal RMS (dB), smoothed vocal-active mask, and normalized vocal energy."""
    n_bars = len(bar_frames)
    voc_db = np.full(n_bars, -90.0, dtype=np.float64)
    voc_region = np.zeros(n_bars, dtype=bool)
    voc_strong = np.zeros(n_bars, dtype=bool)
    voc_z = np.zeros(n_bars, dtype=np.float64)
    if voc_path is None:
        return False, voc_db, voc_region, voc_strong, voc_z

    y_voc, _ = _load_mono_22k(voc_path)
    for i, b in enumerate(bar_frames):
        s0 = max(0, int(round(b["start_sec"] * sr)))
        s1 = min(len(y_voc), max(s0 + 1, int(round(b["end_sec"] * sr))))
        if s1 > s0:
            voc_db[i] = float(20.0 * np.log10(np.sqrt(np.mean(y_voc[s0:s1] ** 2) + 1e-12)))

    voc_p90 = float(np.percentile(voc_db[active_idx], 90))
    voc_thr = max(-42.0, voc_p90 - 18.0)
    voc_strong = voc_db >= voc_thr
    if voc_p90 <= -42.0 or float(np.mean(voc_strong[active_idx])) < 0.15:
        return False, voc_db, voc_region, voc_strong, voc_z

    voc_region = voc_strong.copy()
    # Bridge short instrumental breaths (<= 2 bars) inside vocal phrases
    i = 0
    while i < n_bars:
        if not voc_region[i]:
            j = i
            while j < n_bars and not voc_region[j]:
                j += 1
            if i > 0 and j < n_bars and (j - i) <= 2:
                voc_region[i:j] = True
            i = j
        else:
            i += 1

    # Drop isolated vocal blips (<= 3 bars) surrounded by >= 3 instrumental bars
    i = 0
    while i < n_bars:
        if voc_region[i]:
            j = i
            while j < n_bars and voc_region[j]:
                j += 1
            if (
                (j - i) <= 3
                and (i == 0 or not any(voc_region[max(0, i - 3) : i]))
                and (j == n_bars or not any(voc_region[j : min(n_bars, j + 3)]))
            ):
                voc_region[i:j] = False
            i = j
        else:
            i += 1

    v_idx = [k for k in active_idx if voc_strong[k]] or active_idx
    v_mu = float(np.mean(voc_db[v_idx]))
    v_sd = float(np.std(voc_db[v_idx])) + 1e-6
    voc_z = np.clip((voc_db - v_mu) / v_sd, -3.0, 3.0)
    return True, voc_db, voc_region, voc_strong, voc_z


def _assign_song_form_roles(
    segs: list[dict],
    bar_frames: list[dict],
    active_count: int,
    drum_z: np.ndarray,
    C_norm: np.ndarray,
    T_norm: np.ndarray,
    use_vocals: bool,
    voc_db: np.ndarray,
    make_seg: Callable[[int, int], dict],
) -> list[dict]:
    """Cluster vocal/active segments by harmonic/timbral similarity and label song-form roles."""
    cand_seg_idxs = [idx for idx, s in enumerate(segs) if not s["is_tacet"] and (not use_vocals or s["is_vocal"])]
    if not cand_seg_idxs:
        cand_seg_idxs = [idx for idx, s in enumerate(segs) if not s["is_tacet"]]

    m_act = len(cand_seg_idxs)
    if m_act >= 2:
        sim_mat = np.eye(m_act, dtype=np.float64)
        for a_i in range(m_act):
            sa = segs[cand_seg_idxs[a_i]]
            ca = C_norm[sa["i0"] : sa["i1"] + 1]
            ta = np.mean(T_norm[sa["i0"] : sa["i1"] + 1], axis=0)
            ta /= np.linalg.norm(ta) + 1e-8
            for b_i in range(a_i + 1, m_act):
                sb = segs[cand_seg_idxs[b_i]]
                cb = C_norm[sb["i0"] : sb["i1"] + 1]
                tb = np.mean(T_norm[sb["i0"] : sb["i1"] + 1], axis=0)
                tb /= np.linalg.norm(tb) + 1e-8

                sim_c = _chroma_seq_similarity(ca, cb)
                sim_t = max(0.0, float(np.dot(ta, tb)))
                if use_vocals:
                    d_loud = 0.55 * abs(sa["z_voc"] - sb["z_voc"]) + 0.45 * abs(sa["z_mix"] - sb["z_mix"])
                    feel_pen = 0.95 if sa["feel"] != sb["feel"] else 1.0
                else:
                    d_loud = abs(sa["z_mix"] - sb["z_mix"])
                    feel_pen = 0.90 if sa["feel"] != sb["feel"] else 1.0
                sim_e = float(np.exp(-d_loud / 1.15))
                e_gate = float(np.exp(-max(0.0, d_loud - 0.85) / 0.75))
                s_ab = float(np.clip(feel_pen * e_gate * (0.58 * sim_c + 0.22 * sim_t + 0.20 * sim_e), 0.0, 1.0))
                sim_mat[a_i, b_i] = sim_mat[b_i, a_i] = s_ab

        dist_mat = np.clip(1.0 - sim_mat, 0.0, 1.0)
        np.fill_diagonal(dist_mat, 0.0)
        clu = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=0.50,
        )
        labels = clu.fit_predict(dist_mat)
        for a_i, lbl in enumerate(labels):
            segs[cand_seg_idxs[a_i]]["cid"] = int(lbl)
    elif m_act == 1:
        segs[cand_seg_idxs[0]]["cid"] = 0

    voc_segs = [segs[idx] for idx in cand_seg_idxs]
    if not voc_segs:
        for idx, s in enumerate(segs):
            s["role"] = "Intro" if idx == 0 else ("Outro" if idx == len(segs) - 1 else "Break")
        return segs

    by_cid: dict[int, list[int]] = {}
    for ai, s in enumerate(voc_segs):
        by_cid.setdefault(s["cid"], []).append(ai)

    def _is_bookend_only(cid: int) -> bool:
        if use_vocals:
            return False
        idxs = by_cid[cid]
        return all(voc_segs[k]["pos_mid"] < 0.14 or voc_segs[k]["pos_mid"] > 0.82 for k in idxs)

    repeating = [
        cid
        for cid, idxs in by_cid.items()
        if len(idxs) >= 2 and sum(voc_segs[k]["len"] for k in idxs) >= 6 and not _is_bookend_only(cid)
    ]
    truly_repeating = [
        cid for cid in repeating if any(b - a >= 2 for a, b in zip(by_cid[cid], by_cid[cid][1:]))
    ]
    cand_ch = truly_repeating or repeating

    chorus_cid: Optional[int] = None
    if cand_ch:
        has_any_late_cluster = any(max(voc_segs[k]["pos_mid"] for k in by_cid[c]) >= 0.62 for c in cand_ch)

        def _c_score(cid: int) -> float:
            idxs = by_cid[cid]
            e_comb = float(np.mean([voc_segs[k]["energy"] for k in idxs]))
            e_mix = float(np.mean([voc_segs[k]["z_mix"] for k in idxs]))
            e_voc = float(np.mean([voc_segs[k]["z_voc"] for k in idxs])) if use_vocals else 0.0
            cd = float(np.mean([voc_segs[k]["cym_drive"] for k in idxs]))
            cov = sum(voc_segs[k]["len"] for k in idxs) / max(1, active_count)
            max_pos = max(voc_segs[k]["pos_mid"] for k in idxs)
            has_late = (
                1.0 if max_pos >= 0.62 else (0.3 if max_pos >= 0.45 else (-0.6 if has_any_late_cluster else 0.0))
            )
            early_pen = -0.65 if (not use_vocals and voc_segs[idxs[0]]["pos_mid"] < 0.12) else 0.0
            return (
                1.50 * e_comb
                + 0.60 * e_mix
                + 0.80 * e_voc
                + 0.35 * cd
                + 0.35 * min(cov, 0.40)
                + 0.65 * has_late
                + early_pen
            )

        chorus_cid = max(cand_ch, key=_c_score)
        best_ch_e = float(np.mean([voc_segs[k]["energy"] for k in by_cid[chorus_cid]]))
        max_int_e = max(
            (s["energy"] for s in voc_segs if 0.15 <= s["pos_mid"] <= 0.88 and s["len"] >= 4),
            default=best_ch_e,
        )
        if best_ch_e < -0.15 and max_int_e - best_ch_e > 0.65:
            chorus_cid = None

    if chorus_cid is None:
        cands = [ai for ai, s in enumerate(voc_segs) if s["len"] >= 4 and 0.15 <= s["pos_mid"] <= 0.90] or list(
            range(len(voc_segs))
        )
        best_ai = max(
            cands,
            key=lambda ai: voc_segs[ai]["energy"]
            + 0.5 * voc_segs[ai]["z_mix"]
            + (0.6 * voc_segs[ai]["z_voc"] if use_vocals else 0.0),
        )
        chorus_cid = voc_segs[best_ai]["cid"]

    chorus_ais = sorted(by_cid[chorus_cid])
    first_ch = chorus_ais[0]
    last_ch = chorus_ais[-1]

    other_cids = [cid for cid in by_cid if cid != chorus_cid and not _is_bookend_only(cid)]
    verse_cid: Optional[int] = None
    if other_cids:
        def _v_score(cid: int) -> float:
            idxs = [k for k in by_cid[cid] if k < last_ch]
            if not idxs:
                return -9.0
            tot_bars_pre = sum(voc_segs[k]["len"] for k in idxs)
            if tot_bars_pre < 5:
                return -7.0
            cnt = len(idxs)
            e_mix = float(np.mean([voc_segs[k]["z_mix"] for k in idxs]))
            e_voc = float(np.mean([voc_segs[k]["z_voc"] for k in idxs])) if use_vocals else 0.0
            e_comb = float(np.mean([voc_segs[k]["energy"] for k in idxs]))
            cov_pre = tot_bars_pre / max(1, active_count)
            before_first_ch = 1.0 if any(k < first_ch for k in idxs) else 0.0
            precedes_ch = sum(1 for k in idxs if (k + 1 in chorus_ais) or (k + 2 in chorus_ais))
            starts_bar0_pen = (
                -0.60 if (not use_vocals and 0 in idxs and voc_segs[0]["pos_mid"] < 0.10 and first_ch >= 2) else 0.0
            )
            whisper_pen = -0.80 if (use_vocals and e_voc < -1.6) else 0.0
            return (
                0.80 * min(cnt, 3)
                + 0.75 * before_first_ch
                + 0.45 * min(precedes_ch, 2)
                + 1.20 * min(cov_pre, 0.35)
                - 0.55 * e_mix
                - 0.40 * e_voc
                - 0.20 * e_comb
                + starts_bar0_pen
                + whisper_pen
            )

        best_v = max(other_cids, key=_v_score)
        if _v_score(best_v) > -5.0:
            verse_cid = best_v

    for ai, s in enumerate(voc_segs):
        if s["cid"] == chorus_cid:
            s["role"] = "Chorus"
        elif ai > last_ch and s["pos_mid"] >= 0.70:
            s["role"] = "Outro"
        elif verse_cid is not None and s["cid"] == verse_cid:
            s["role"] = "Verse"

    # Promote an immediately adjacent Verse-B sibling that has Verse-level vocal loudness (e.g. feel shift A->B)
    if verse_cid is not None and use_vocals:
        v_zvoc = float(np.mean([s["z_voc"] for s in voc_segs if s["role"] == "Verse"]))
        c_zvoc = float(np.mean([s["z_voc"] for s in voc_segs if s["role"] == "Chorus"]))
        for ai, s in enumerate(voc_segs):
            if s["role"] == "" and ai > 0 and voc_segs[ai - 1]["role"] == "Verse":
                prev_s = voc_segs[ai - 1]
                prev_already_paired = (
                    ai >= 2
                    and voc_segs[ai - 2]["role"] == "Verse"
                    and prev_s["i0"] == voc_segs[ai - 2]["i1"] + 1
                )
                precedes_chorus = (
                    ai + 1 < len(voc_segs)
                    and voc_segs[ai + 1]["role"] == "Chorus"
                    and s["i1"] + 1 == voc_segs[ai + 1]["i0"]
                )
                if (
                    not prev_already_paired
                    and not precedes_chorus
                    and s["i0"] == prev_s["i1"] + 1
                    and abs(s["z_voc"] - v_zvoc) <= 0.65
                    and s["z_voc"] < c_zvoc - 0.4
                ):
                    s["role"] = "Verse"

    if not use_vocals:
        for ai in range(first_ch):
            if voc_segs[ai]["role"] != "":
                break
            if ai == 0 or voc_segs[ai]["pos_mid"] < 0.18:
                voc_segs[ai]["role"] = "Intro"

    has_verse_before_ch1 = any(voc_segs[k]["role"] == "Verse" for k in range(first_ch))
    pre_cids: set[int] = set()
    for ai, s in enumerate(voc_segs):
        if (
            s["role"] == ""
            and ai + 1 < len(voc_segs)
            and voc_segs[ai + 1]["role"] == "Chorus"
            and ai > 0
            and (ai > first_ch or has_verse_before_ch1)
            and s["i1"] + 1 == voc_segs[ai + 1]["i0"]
        ):
            if voc_segs[ai - 1]["role"] in ("Verse", "Intro") or s["cid"] in pre_cids or s["pos_mid"] < 0.65:
                s["role"] = "Pre-Chorus"
                pre_cids.add(s["cid"])
    for ai, s in enumerate(voc_segs):
        if s["role"] == "" and s["cid"] in pre_cids and ai + 1 < len(voc_segs) and voc_segs[ai + 1]["role"] == "Chorus":
            s["role"] = "Pre-Chorus"

    intro_cids = {x["cid"] for x in voc_segs if x["role"] == "Intro"}
    first_verse = next((k for k in range(first_ch) if voc_segs[k]["role"] == "Verse"), None)
    for ai, s in enumerate(voc_segs):
        if s["role"] != "":
            continue
        if ai < first_ch:
            if first_verse is None:
                s["role"] = "Verse"
            elif ai < first_verse:
                s["role"] = "Intro"
            else:
                s["role"] = "Pre-Chorus"
        elif ai > last_ch:
            s["role"] = "Outro" if s["pos_mid"] >= 0.70 else "Bridge"
        elif s["cid"] in intro_cids:
            s["role"] = "Interlude"
        elif s["pos_mid"] >= 0.45 and not any(x["role"] == "Bridge" for x in voc_segs[:ai]):
            s["role"] = "Bridge"
        else:
            s["role"] = "Interlude"

    # Assign tacet spans and instrumental (non-vocal) spans between vocal sections
    first_body_idx = next(
        (idx for idx, s in enumerate(segs) if not s["is_tacet"] and s["role"] not in ("", "Intro")),
        len(segs),
    )
    last_voc_idx = max((idx for idx, s in enumerate(segs) if not s["is_tacet"] and s["role"] != ""), default=-1)
    last_ch_idx = max((idx for idx, s in enumerate(segs) if s["role"] == "Chorus"), default=last_voc_idx)
    for idx, s in enumerate(segs):
        if s["is_tacet"]:
            s["role"] = "Intro" if idx == 0 else ("Outro" if idx == len(segs) - 1 else "Break")
        elif s["role"] == "":
            if idx < first_body_idx:
                s["role"] = "Intro"
            elif idx > last_voc_idx or (idx > last_ch_idx and s["pos_mid"] >= 0.82):
                s["role"] = "Outro"
            else:
                s["role"] = "Interlude"

    # Merge adjacent same-role segments while preserving distinct Intro parts and Verse A/B halves
    merged: list[dict] = []
    for s in segs:
        if merged and s["is_tacet"] and merged[-1]["is_tacet"] and s["role"] == merged[-1]["role"]:
            prev = merged[-1]
            upd = make_seg(prev["i0"], s["i1"])
            upd["cid"] = prev["cid"]
            upd["role"] = prev["role"]
            merged[-1] = upd
        elif (
            merged
            and not s["is_tacet"]
            and not merged[-1]["is_tacet"]
            and s["role"] == merged[-1]["role"]
            and s["feel"] == merged[-1]["feel"]
            and (
                (s["role"] in ("Outro", "Interlude", "Chorus", "Bridge"))
                or (
                    s["role"] == "Intro"
                    and (merged[-1]["len"] + s["len"] <= 18 or abs(s["z_mix"] - merged[-1]["z_mix"]) < 0.70)
                )
                or (
                    s["role"] == "Verse"
                    and abs(s["z_drum"] - merged[-1]["z_drum"]) < 0.55
                    and abs(s["z_mix"] - merged[-1]["z_mix"]) < 0.55
                    and merged[-1]["len"] + s["len"] <= 12
                )
            )
        ):
            prev = merged[-1]
            upd = make_seg(prev["i0"], s["i1"])
            upd["cid"] = prev["cid"]
            upd["role"] = prev["role"]
            merged[-1] = upd
        else:
            merged.append(s)

    # Sub-split standalone long Verses (>= 14 bars) into A/B halves on genuine internal cues
    split_segs: list[dict] = []
    for idx_m, s in enumerate(merged):
        adj_prev_v = idx_m > 0 and not merged[idx_m - 1]["is_tacet"] and merged[idx_m - 1]["role"] == "Verse"
        adj_next_v = (
            idx_m + 1 < len(merged) and not merged[idx_m + 1]["is_tacet"] and merged[idx_m + 1]["role"] == "Verse"
        )
        if not s["is_tacet"] and s["role"] == "Verse" and s["len"] >= 14 and not (adj_prev_v or adj_next_v):
            i0, i1 = s["i0"], s["i1"]
            lo, hi = i0 + 6, i1 - 5
            best_p: Optional[int] = None
            best_sc = 0.0
            seg_vmed = float(np.median(voc_db[i0 : i1 + 1])) if use_vocals else -90.0
            for p in range(lo, hi + 1):
                sc = 0.0
                if use_vocals and voc_db[p] <= seg_vmed - 12.0:
                    sc += 2.0
                if bar_frames[p]["feel"] != bar_frames[p - 1]["feel"]:
                    sc += 1.5
                pre_d = float(np.mean(drum_z[max(i0, p - 4) : p]))
                post_d = float(np.mean(drum_z[p : min(i1 + 1, p + 4)]))
                if abs(post_d - pre_d) >= 0.65:
                    sc += 1.0
                w = min(p - i0, i1 - p + 1)
                if w >= 6:
                    rep = float(np.mean(np.sum(C_norm[i0 : i0 + w] * C_norm[p : p + w], axis=1)))
                    if rep >= 0.45:
                        sc += 0.9 * rep
                if sc > 0.0 and ((p - i0) % 4 == 0):
                    sc += 0.4
                if sc > best_sc:
                    best_sc, best_p = sc, p
            if best_p is not None and best_sc >= 1.4:
                s1 = make_seg(i0, best_p - 1)
                s1["cid"] = s["cid"]
                s1["role"] = "Verse"
                s2 = make_seg(best_p, i1)
                s2["cid"] = s["cid"]
                s2["role"] = "Verse"
                split_segs.extend([s1, s2])
                continue
        split_segs.append(s)

    return split_segs


def _segment_song_structure(
    audio_path: Path,
    bar_frames: list[dict],
    stems: Optional[dict[str, Path]] = None,
) -> list[SectionInfo]:
    """Detect downbeat-aligned structural boundaries and cluster sections into song-form roles."""
    y_mix, sr = _load_mono_22k(audio_path)
    n_bars = len(bar_frames)
    if n_bars == 0:
        return []

    # Use no_drums stem for harmonic/melodic features unless nearly silent (e.g. drums-only track)
    y_harm = y_mix
    if stems and stems.get("no_drums") and Path(stems["no_drums"]).exists():
        y_nd, _ = _load_mono_22k(Path(stems["no_drums"]))
        mix_rms = float(np.sqrt(np.mean(y_mix ** 2) + 1e-12))
        nd_rms = float(np.sqrt(np.mean(y_nd ** 2) + 1e-12))
        if nd_rms > 1e-3 and nd_rms >= 0.15 * mix_rms:
            y_harm = y_nd

    med_bar_dur = float(np.median([max(0.2, b["end_sec"] - b["start_sec"]) for b in bar_frames]))
    l_short = min(max(2, min(4, int(round(5.5 / max(med_bar_dur, 0.5))))), max(1, n_bars // 6))
    l_long = min(max(4, min(8, int(round(10.0 / max(med_bar_dur, 0.5))))), max(1, n_bars // 4))
    min_sec_bars = max(4, min(7, int(round(9.0 / max(med_bar_dur, 0.5)))))
    if n_bars < 40:
        min_sec_bars = max(3, min(min_sec_bars, n_bars // 6))
    persist_bars = max(2, min(4, min_sec_bars // 2))
    cym_persist_bars = max(3, min_sec_bars - 1)

    active_idx = [i for i, b in enumerate(bar_frames) if not b["is_tacet"]] or list(range(n_bars))

    active_cym_dbs = [
        float(20.0 * np.log10(max(bar_frames[i]["hh_rms"], bar_frames[i]["ride_rms"], bar_frames[i]["crash_rms"]) + 1e-9))
        for i in active_idx
    ]
    cym_p85_db = float(np.percentile(active_cym_dbs, 85)) if active_cym_dbs else -40.0

    # Bar-synchronized harmonic, timbral, dynamics & drum regime features
    hop = 512
    chroma = librosa.feature.chroma_cens(y=y_harm, sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y_harm, sr=sr, n_mfcc=13, hop_length=hop)[1:]
    contrast = librosa.feature.spectral_contrast(y=y_harm, sr=sr, hop_length=hop)
    s_mag = np.abs(librosa.stft(y_harm, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    mid_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    mid_ratio_frames = np.sum(s_mag[mid_mask] ** 2, axis=0) / (np.sum(s_mag ** 2, axis=0) + 1e-12)

    n_frames = min(chroma.shape[1], mfcc.shape[1], contrast.shape[1], mid_ratio_frames.shape[0])
    C_bar = np.zeros((n_bars, 12), dtype=np.float64)
    M_bar = np.zeros((n_bars, 12), dtype=np.float64)
    K_bar = np.zeros((n_bars, contrast.shape[0]), dtype=np.float64)
    mid_bar = np.zeros(n_bars, dtype=np.float64)
    mix_db = np.zeros(n_bars, dtype=np.float64)
    harm_db = np.zeros(n_bars, dtype=np.float64)
    drum_feats = np.zeros((n_bars, 4), dtype=np.float64)
    cymbal_modes: list[str] = []

    for i, b in enumerate(bar_frames):
        f0 = min(max(0, n_frames - 1), max(0, int(librosa.time_to_frames(b["start_sec"], sr=sr, hop_length=hop))))
        f1 = min(n_frames, max(f0 + 1, int(librosa.time_to_frames(b["end_sec"], sr=sr, hop_length=hop))))
        C_bar[i] = np.mean(chroma[:, f0:f1], axis=1)
        M_bar[i] = np.mean(mfcc[:, f0:f1], axis=1)
        K_bar[i] = np.mean(contrast[:, f0:f1], axis=1)
        mid_bar[i] = float(np.mean(mid_ratio_frames[f0:f1]))

        s0 = max(0, int(round(b["start_sec"] * sr)))
        s1 = min(len(y_mix), max(s0 + 1, int(round(b["end_sec"] * sr))))
        mix_db[i] = float(20.0 * np.log10(np.sqrt(np.mean(y_mix[s0:s1] ** 2) + 1e-12)))
        s1h = min(len(y_harm), max(s0 + 1, int(round(b["end_sec"] * sr))))
        harm_db[i] = float(20.0 * np.log10(np.sqrt(np.mean(y_harm[s0:s1h] ** 2) + 1e-12)))

        drum_feats[i] = [
            b["drums_rms_db"] / 20.0,
            1.0 if b["feel"] == "half_time" else 0.0,
            b["ride_rms"] / (b["hh_rms"] + b["ride_rms"] + 1e-6),
            b["crash_rms"] / (b["hh_rms"] + b["ride_rms"] + b["crash_rms"] + 1e-6),
        ]

        ride_db = float(20.0 * np.log10(b["ride_rms"] + 1e-9))
        if b["is_tacet"]:
            cymbal_modes.append("tacet")
        elif b["crash_rms"] > 1.15 * max(b["hh_rms"], b["ride_rms"]) and b["crash_rms"] > 0.02:
            cymbal_modes.append("crash")
        elif b["ride_rms"] > 1.35 * b["hh_rms"] and ride_db > (cym_p85_db - 18.0):
            cymbal_modes.append("ride")
        else:
            cymbal_modes.append("hh")

    voc_path = _resolve_vocals_path(stems)
    use_vocals, voc_db, voc_region, voc_strong, voc_z = _compute_vocal_activity(
        voc_path, bar_frames, sr, active_idx
    )

    # Center chroma across active bars so song-key DC floor does not inflate unrelated similarities
    C_cent = _zscore_active(C_bar, active_idx)
    C_norm = C_cent / (np.linalg.norm(C_cent, axis=1, keepdims=True) + 1e-8)

    T_raw = np.hstack(
        [
            _zscore_active(M_bar, active_idx),
            0.8 * _zscore_active(K_bar, active_idx),
            0.7 * _zscore_active(mid_bar[:, None], active_idx),
        ]
    )
    T_norm = T_raw / (np.linalg.norm(T_raw, axis=1, keepdims=True) + 1e-8)

    mix_z = _zscore_active(mix_db[:, None], active_idx)[:, 0]
    harm_z = _zscore_active(harm_db[:, None], active_idx)[:, 0]
    drum_z = _zscore_active(np.array([b["drums_rms_db"] for b in bar_frames], dtype=np.float64)[:, None], active_idx)[:, 0]
    D_z = _zscore_active(drum_feats, active_idx)

    X_parts = [
        1.25 * C_cent / np.sqrt(12.0),
        0.95 * _zscore_active(M_bar, active_idx) / np.sqrt(12.0),
        0.80 * _zscore_active(K_bar, active_idx) / np.sqrt(max(1, contrast.shape[0])),
        0.75 * mix_z[:, None],
        0.55 * harm_z[:, None],
        0.65 * D_z / 2.0,
    ]
    if use_vocals:
        X_parts.append(0.95 * voc_region.astype(np.float64)[:, None])
        X_parts.append(0.55 * np.where(voc_strong, voc_z, -1.5)[:, None])
    X = np.hstack(X_parts)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        ssm = Xn @ Xn.T
        ssm_harm = 0.65 * (C_norm @ C_norm.T) + 0.35 * (T_norm @ T_norm.T)

    nov_s = _checkerboard_novelty(ssm, l_short)
    nov_l = _checkerboard_novelty(ssm, l_long)
    if np.max(nov_s) > 0:
        nov_s = nov_s / (float(np.std(nov_s[active_idx])) + 1e-6)
    if np.max(nov_l) > 0:
        nov_l = nov_l / (float(np.std(nov_l[active_idx])) + 1e-6)

    R_lag = np.zeros((n_bars, n_bars), dtype=np.float64)
    for lag in range(1, n_bars):
        R_lag[lag, lag:] = ssm_harm[np.arange(lag, n_bars), np.arange(0, n_bars - lag)]
        R_lag[lag, :lag] = ssm_harm[np.arange(0, lag), np.arange(n_bars - lag, n_bars)]
    R_smooth = scipy.ndimage.median_filter(R_lag, size=(1, 3))
    nov_sf = np.zeros(n_bars, dtype=np.float64)
    w_sf = max(2, l_short)
    for i in range(w_sf, n_bars - w_sf):
        v_pre = np.mean(R_smooth[:, i - w_sf : i], axis=1)
        v_post = np.mean(R_smooth[:, i : i + w_sf], axis=1)
        nov_sf[i] = float(np.linalg.norm(v_post - v_pre))
    if np.max(nov_sf) > 0:
        nov_sf = nov_sf / (float(np.std(nov_sf[active_idx])) + 1e-6)

    novelty = 0.35 * nov_l + 0.30 * nov_s + 0.35 * nov_sf
    act_nov = novelty[active_idx]
    nov_med = float(np.median(act_nov)) if len(act_nov) else 0.0
    nov_thresh = float(np.mean(act_nov) + 0.65 * np.std(act_nov)) if len(act_nov) else 0.0

    boundaries: set[int] = {0}

    # 1. Mandatory tacet <-> active transitions
    for i in range(1, n_bars):
        if bar_frames[i]["is_tacet"] != bar_frames[i - 1]["is_tacet"]:
            boundaries.add(i)

    # 2. Sustained Vocal <-> Instrumental transitions with 1-bar pickup/anacrusis snap
    if use_vocals:
        ins_floor = float(np.percentile(voc_db[~voc_region], 50)) if np.any(~voc_region) else -80.0
        v_runs: list[tuple[int, int, bool]] = []
        i = 0
        while i < n_bars:
            j = i
            while j < n_bars and voc_region[j] == voc_region[i]:
                j += 1
            v_runs.append((i, j, bool(voc_region[i])))
            i = j
        for r_idx in range(1, len(v_runs)):
            a, b, is_v = v_runs[r_idx]
            prev_a, prev_b, _ = v_runs[r_idx - 1]
            if (b - a) >= 3 and (prev_b - prev_a) >= 3 and not bar_frames[a]["is_tacet"]:
                bnd = a
                if is_v and a > 1 and not bar_frames[a - 1]["is_tacet"]:
                    has_pickup_voc = voc_db[a - 1] >= max(-65.0, ins_floor + 12.0)
                    feel_shifted_prev = bar_frames[a - 1]["feel"] != bar_frames[a - 2]["feel"]
                    nov_prev_higher = novelty[a - 1] > novelty[a] * 1.05
                    if has_pickup_voc or feel_shifted_prev or nov_prev_higher:
                        bnd = a - 1
                        voc_region[a - 1] = True
                if all(abs(bnd - existing) >= 3 for existing in boundaries):
                    boundaries.add(bnd)

    # 3. Sustained feel transitions (half_time <-> standard)
    for i in range(1, n_bars):
        f_prev, f_cur = bar_frames[i - 1]["feel"], bar_frames[i]["feel"]
        if "tacet" not in (f_prev, f_cur) and f_prev != f_cur:
            if i + persist_bars <= n_bars and all(
                bar_frames[i + k]["feel"] == f_cur for k in range(persist_bars)
            ):
                if all(abs(i - b) >= min_sec_bars for b in boundaries):
                    boundaries.add(i)

    # 4. Acoustic + lag novelty peaks ranked by prominence
    if np.max(novelty) > 0:
        peaks = librosa.util.peak_pick(
            novelty,
            pre_max=max(2, l_short // 2),
            post_max=max(2, l_short // 2),
            pre_avg=max(3, l_short),
            post_avg=max(3, l_short),
            delta=max(0.15, 0.25 * float(np.std(act_nov))),
            wait=min_sec_bars,
        )
        ranked_peaks = sorted(
            (int(p) for p in peaks if novelty[int(p)] >= nov_thresh and not bar_frames[int(p)]["is_tacet"]),
            key=lambda p: float(novelty[p]),
            reverse=True,
        )
        for p in ranked_peaks:
            if all(abs(p - b) >= min_sec_bars for b in boundaries):
                boundaries.add(p)

    # 5. Sustained cymbal regime shifts supported by >= median structural novelty
    for i in range(1, n_bars):
        if (
            cymbal_modes[i] != "tacet"
            and cymbal_modes[i - 1] != "tacet"
            and cymbal_modes[i] != cymbal_modes[i - 1]
            and i + cym_persist_bars <= n_bars
            and all(cymbal_modes[i + k] == cymbal_modes[i] for k in range(cym_persist_bars))
            and float(np.max(novelty[max(0, i - 1) : min(n_bars, i + 2)])) >= nov_med
        ):
            if all(abs(i - b) >= min_sec_bars for b in boundaries):
                boundaries.add(i)

    # 6. Split overlong active spans (> ~28s) at strongest internal novelty peak
    max_span_bars = max(16, int(round(28.0 / max(med_bar_dur, 0.5))))
    changed = True
    while changed:
        changed = False
        sb = sorted(boundaries)
        for idx_s, i0 in enumerate(sb):
            i1 = (sb[idx_s + 1] - 1) if idx_s + 1 < len(sb) else (n_bars - 1)
            if (i1 - i0 + 1) > max_span_bars and not all(bar_frames[k]["is_tacet"] for k in range(i0, i1 + 1)):
                lo = i0 + min_sec_bars
                hi = i1 - min_sec_bars + 1
                if hi > lo:
                    best_p = lo + int(np.argmax(novelty[lo:hi]))
                    if novelty[best_p] >= 0.25 * nov_thresh:
                        boundaries.add(best_p)
                        changed = True
                        break

    sorted_b = sorted(boundaries)
    spans = [
        (sorted_b[idx], (sorted_b[idx + 1] - 1) if idx + 1 < len(sorted_b) else (n_bars - 1))
        for idx in range(len(sorted_b))
    ]
    spans = [(i0, i1) for i0, i1 in spans if i1 >= i0]

    def _make_seg(i0: int, i1: int) -> dict:
        sub_bars = bar_frames[i0 : i1 + 1]
        seg_len = i1 - i0 + 1
        is_all_tacet = all(b["is_tacet"] for b in sub_bars)
        e_mix = float(np.mean(mix_z[i0 : i1 + 1]))
        e_drum = float(np.mean(drum_z[i0 : i1 + 1]))
        feels_all = [b["feel"] for b in sub_bars if not b["is_tacet"]]
        dom_feel = "tacet" if is_all_tacet else (max(set(feels_all), key=feels_all.count) if feels_all else "standard")
        cym_drive = float(
            np.mean(
                [
                    1.0 if (cymbal_modes[k] == "crash" or bar_frames[k]["crash_rms"] > 0.025) else 0.0
                    for k in range(i0, i1 + 1)
                ]
            )
        )
        v_str_frac = float(np.mean(voc_strong[i0 : i1 + 1])) if use_vocals else 1.0
        v_reg_frac = float(np.mean(voc_region[i0 : i1 + 1])) if use_vocals else 1.0
        v_str_vals = [voc_z[k] for k in range(i0, i1 + 1) if voc_strong[k]] if use_vocals else []
        z_voc = float(np.mean(v_str_vals)) if v_str_vals else -1.5
        # Whisper/bleed gate: short segments with near-floor vocals do not count as sung song-form sections
        is_voc = (not is_all_tacet) and (
            (not use_vocals)
            or (v_reg_frac >= 0.50 and v_str_frac >= 0.40 and (z_voc > -1.6 or seg_len >= 8))
        )
        energy = (0.40 * e_mix + 0.30 * e_drum + 0.30 * z_voc) if (use_vocals and is_voc) else (0.55 * e_mix + 0.45 * e_drum)
        return {
            "i0": i0,
            "i1": i1,
            "len": seg_len,
            "is_tacet": is_all_tacet,
            "is_vocal": is_voc,
            "z_mix": e_mix,
            "z_drum": e_drum,
            "z_voc": z_voc,
            "energy": energy,
            "cym_drive": cym_drive,
            "pos_mid": 0.5 * (i0 + i1) / max(1, n_bars - 1),
            "feel": dom_feel,
            "cid": -1,
            "role": "",
        }

    segs = [_make_seg(i0, i1) for i0, i1 in spans]

    final_segs = _assign_song_form_roles(
        segs=segs,
        bar_frames=bar_frames,
        active_count=len(active_idx),
        drum_z=drum_z,
        C_norm=C_norm,
        T_norm=T_norm,
        use_vocals=use_vocals,
        voc_db=voc_db,
        make_seg=_make_seg,
    )

    # Group consecutive active Verse halves so Verse 1 -> Verse 1A / Verse 1B, Verse 2 -> Verse 2A / Verse 2B
    groups: list[tuple[str, list[int]]] = []
    idx_g = 0
    while idx_g < len(final_segs):
        sg = final_segs[idx_g]
        if not sg["is_tacet"] and sg["role"] == "Verse":
            end_g = idx_g + 1
            while end_g < len(final_segs) and not final_segs[end_g]["is_tacet"] and final_segs[end_g]["role"] == "Verse":
                end_g += 1
            groups.append(("Verse", list(range(idx_g, end_g))))
            idx_g = end_g
        else:
            groups.append((sg["role"], [idx_g]))
            idx_g += 1

    role_totals: dict[str, int] = {}
    for role, _ in groups:
        if role not in _FIXED_SECTION_ROLES:
            role_totals[role] = role_totals.get(role, 0) + 1

    role_seen: dict[str, int] = {}
    seg_labels: list[tuple[str, str]] = [("", "")] * len(final_segs)
    for role, idxs in groups:
        if role in _FIXED_SECTION_ROLES:
            for k in idxs:
                is_all_tacet = final_segs[k]["is_tacet"]
                if is_all_tacet:
                    tacet_names = {
                        "Intro": "前奏 (無鼓)",
                        "Break": "過門休止 (無鼓)",
                        "Outro": "尾奏淡出 (無鼓)",
                    }
                    seg_labels[k] = (role, tacet_names[role])
                else:
                    seg_labels[k] = (role, _ROLE_ZH[role])
        else:
            role_seen[role] = role_seen.get(role, 0) + 1
            n_role = role_seen[role]
            multi = role_totals.get(role, 0) > 1
            if len(idxs) > 1:
                for sub_i, k in enumerate(idxs):
                    letter = chr(ord("A") + sub_i)
                    suffix = f"{n_role}{letter}" if multi else letter
                    seg_labels[k] = (f"{role} {suffix}", f"{_ROLE_ZH[role]} {suffix}")
            else:
                k = idxs[0]
                if multi:
                    seg_labels[k] = (f"{role} {n_role}", f"{_ROLE_ZH[role]} {n_role}")
                else:
                    seg_labels[k] = (role, _ROLE_ZH[role])

    sections: list[SectionInfo] = []
    for s_idx, s in enumerate(final_segs):
        i0, i1 = s["i0"], s["i1"]
        sub_bars = bar_frames[i0 : i1 + 1]
        is_all_tacet = s["is_tacet"]
        dom_feel = s["feel"]
        code, name = seg_labels[s_idx]

        if not is_all_tacet and dom_feel == "half_time":
            name = f"{name} · Half-Time"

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
    sections = _segment_song_structure(audio_path, bar_frames, stems=stems)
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
