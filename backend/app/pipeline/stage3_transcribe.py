"""Stage 3: 8+ voice drum transcription, cross-stem bleed gate, tom F0 clustering & quantization."""

from __future__ import annotations

import bisect
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import librosa
import numpy as np
import scipy.signal
from sklearn.cluster import KMeans

from app.models.score import (
    LOWER_VOICES,
    UPPER_VOICES,
    BarData,
    HitEvent,
    SectionInfo,
    TupletGroup,
    VoiceCode,
)
from app.pipeline import event_trace as trace
from app.pipeline.strike_grid import repair_phase, repeated_strokes, stabilize_beats, adapt_triplet_grid
from app.pipeline.articulation import paired_toms, hat_details, recover_hat_runs, open_hat_eighths
from app.pipeline.diagnostics import review_risks
from app.pipeline.recovery import recover_masked_hits
from app.pipeline.nuance import refine_articulations, refine_dynamics
from app.pipeline.adtof_adapter import ADTOF_FPS, run_adtof_on_drums, run_adtof_on_mix

logger = logging.getLogger(__name__)

SR_ANALYSIS = 44100
HOP_ONSET = 128  # ~2.90 ms at 44100 Hz

# Minimum ADTOF frame activation (sub-threshold) a stem-only rescue must show for its own family.
RESCUE_MIN_ACT: dict[str, float] = {"BD": 0.06, "SG": 0.08, "TT": 0.10, "CYM": 0.06}
# Kick-stem onsets the stem's ADTOF missed are kept only if ADTOF on the unseparated mix also hears a kick:
# against human tabs, rescued kicks the mix model rejects were mostly bass notes bleeding into the kick stem.
RESCUE_MIX_MIN_BD = 0.15
# Open hats that ADTOF on the mix hears as a cymbal and not at all as a hi-hat are crashes the separation
# smeared into the hi-hat stem (human tabs: 125 of 131 such hits were crashes; closed hats never qualified).
MIX_CRASH_MIN_CY = 0.50
MIX_CRASH_MAX_HH = 0.10
# ...and the crash stem must carry real energy: on the isolated-drum-track song the mix model called open hats
# "cymbal" while the crash stem sat ~34 dB under the hi-hat stem (Slash crashes: median ~5 dB, 88% within 18 dB).
MIX_CRASH_MIN_STEM_DB = -18.0
# Toms the drum-stem model hears but the mix model hears as a clear snare: separation turns snare body into
# the toms stem (human tabs: Slash 83% of such false toms sat on a written snare). Real SD+FT unisons keep
# a strong mix tom activation and fail the ratio.
MIX_SNARE_MIN_SD = 0.30
MIX_SNARE_OVER_TT = 2.0
# Floor-tom resonance bleed into kick.wav lacks the 1.5-8 kHz beater click of a real kick.
# Compared against the song's own high-confidence non-tom kicks, false kicks on floor toms sit >=10 dB
# lower in click energy while real BD+Tom unisons stay within ~3 dB (4-song ref: 33 FP vetoed vs 2 TP).
KICK_TOM_BLEED_MIN_TT = 0.35
KICK_TOM_BLEED_MAX_BD = 0.70
KICK_TOM_BLEED_MIN_TOM_RATIO = 0.20
KICK_TOM_BLEED_CLICK_DROP_DB = 10.0
KICK_TOM_BLEED_MIN_REF_KICKS = 10
# Stem routing errors: MDX23C sometimes puts rack toms in the snare stem; ADTOF decides the family.
TOM_REROUTE_MIN_TT = 0.40
TOM_REROUTE_TT_OVER_SD = 1.5
TOM_REROUTE_MAX_SD = 0.45
# Below this SD activation ADTOF rules out a snare; between it and MAX_SD the stem must also lack wire noise.
TOM_REROUTE_CLEAR_SD = 0.20
TOM_REROUTE_WIRE_MARGIN_DB = 4.0
CRASH_PROMOTE_MIN_CY = 0.12
CRASH_RELATIVE_MIN_CY = 0.15
CRASH_RELATIVE_MIN_RATIO = 0.25
# On an isolated drum recording nothing masks the cymbals: open hi-hats reach CY 0.15-0.22 while every crash
# checked against the drum track scored >= 0.5, so the mix-calibrated gates above would promote hi-hats.
CRASH_PROMOTE_MIN_CY_CLEAN = 0.30
CRASH_RELATIVE_MIN_CY_CLEAN = 0.40
# On an isolated drum recording a crash rings for seconds, and under that ring ADTOF's cymbal class bumps to
# 0.3-0.44 on every kick or hat that follows (it was being written as runs of crashes). Every crash confirmed on
# the drum track peaked at CY >= 0.4455, so a re-strike inside the ring must reach that.
CLEAN_CRASH_RING_SEC = 1.4
CLEAN_CRASH_RESTRIKE_MIN_CY = 0.44
# A crash where ADTOF clearly hears a hi-hat while the crash stem stays far below this song's ADTOF-confirmed crashes
# is a hi-hat promoted by its sustain (open hats on 2 and 4). Masked mixes with too few confirmed crashes for a
# baseline keep their crashes: there ADTOF hears real crashes as hi-hats too.
# On 128k AAC, DrumSep moves open hi-hats into the ride stem (zai-chu-fa: 29 reference HO written as RD, mp3 had 3).
# Stem ADTOF HH cannot veto alone: Songsterr-confirmed Slash Ride (B162-172) also scores HH 0.59-0.87. What separates
# them is the ride stem's spectral centroid relative to the song's hi-hats as they appear in the ride stem: false RD
# 0.85-1.07x (mp3 and AAC), Slash Ride 1.12-1.65x. Results are flat for ratios 1.05-1.15.
RIDE_VETO_MIN_HH = 0.5
RIDE_VETO_CENTROID_RATIO = 1.10
RIDE_VETO_MIN_REF_HATS = 16
HAT_LIKE_CRASH_MIN_HH = 0.5
HAT_LIKE_CRASH_MAX_CY = 0.2
CRASH_BASELINE_MIN_COUNT = 8
CRASH_LEVEL_MARGIN_DB = 6.0
HF_CLOSE_MIN_HH = 0.25

UPPER_CYMBAL_VOICES: frozenset[str] = frozenset({"CR2", "CR", "RC", "HH", "HO", "RD", "RB"})

VOICE_PRIORITY: dict[str, int] = {
    "CR": 100,
    "CR2": 98,
    "RC": 96,
    "SR": 95,
    "SD": 90,
    "T1": 86,
    "T2": 85,
    "FT": 84,
    "RB": 74,
    "RD": 70,
    "HO": 68,
    "HH": 65,
    "SG": 40,
    "BD": 100,
    "HF": 60,
}


@dataclass
class RawHit:
    stem: str
    voice: VoiceCode
    time_sec: float
    peak: float
    rms_win: float
    vel: int
    confidence: float
    f0_hz: Optional[float] = None


def _bandpass(
    y: np.ndarray,
    sr: int,
    low: Optional[float],
    high: Optional[float],
    causal: bool = False,
) -> np.ndarray:
    nyq = 0.5 * sr
    if low is not None and high is not None:
        sos = scipy.signal.butter(4, [low / nyq, min(high / nyq, 0.98)], btype="bandpass", output="sos")
    elif low is not None:
        sos = scipy.signal.butter(4, low / nyq, btype="highpass", output="sos")
    elif high is not None:
        sos = scipy.signal.butter(4, min(high / nyq, 0.98), btype="lowpass", output="sos")
    else:
        return y
    filt_fn = scipy.signal.sosfilt if causal else scipy.signal.sosfiltfilt
    return filt_fn(sos, y).astype(np.float32)


def _window_rms(y: np.ndarray, sr: int, t: float, pre_ms: float, post_ms: float) -> float:
    i0 = max(0, int((t - pre_ms / 1000.0) * sr))
    i1 = min(len(y), int((t + post_ms / 1000.0) * sr))
    if i1 <= i0:
        return 0.0
    seg = y[i0:i1]
    return float(np.sqrt(np.mean(seg ** 2)))


def _window_peak(y: np.ndarray, sr: int, t: float, pre_ms: float, post_ms: float) -> float:
    i0 = max(0, int((t - pre_ms / 1000.0) * sr))
    i1 = min(len(y), int((t + post_ms / 1000.0) * sr))
    if i1 <= i0:
        return 0.0
    return float(np.max(np.abs(y[i0:i1])))


class _Evidence:
    """Max ADTOF frame activation per family (BD/SD/TT/HH/CY) around a timestamp.

    Without activations (DSP fallback) every query returns 1.0 so evidence gates pass through.
    """

    _COL = {"BD": 0, "SD": 1, "TT": 2, "HH": 3, "CY": 4}

    def __init__(self, act: Optional[np.ndarray], fps: int = ADTOF_FPS) -> None:
        self.act = act
        self.fps = fps

    @property
    def available(self) -> bool:
        return self.act is not None

    def at(self, t: float, fam: str, win: float = 0.03) -> float:
        if self.act is None:
            return 1.0
        i0 = max(0, int(round((t - win) * self.fps)))
        i1 = min(len(self.act), int(round((t + win) * self.fps)) + 1)
        if i1 <= i0:
            return 0.0
        return float(np.max(self.act[i0:i1, self._COL[fam]]))

    def cym(self, t: float, win: float = 0.03) -> float:
        return max(self.at(t, "HH", win), self.at(t, "CY", win))

    def peak_time(self, t: float, fam: str, win: float = 0.03) -> float:
        if self.act is None:
            return t
        i0 = max(0, int(round((t - win) * self.fps)))
        i1 = min(len(self.act), int(round((t + win) * self.fps)) + 1)
        if i1 <= i0:
            return t
        return float((i0 + int(np.argmax(self.act[i0:i1, self._COL[fam]]))) / self.fps)

    def tom_rerouted(self, t: float) -> bool:
        """True when ADTOF hears a tom, not a snare, at a hit found in the snare stem."""
        if self.act is None:
            return False
        a_sd = self.at(t, "SD")
        a_tt = self.at(t, "TT")
        return a_tt >= TOM_REROUTE_MIN_TT and a_tt >= TOM_REROUTE_TT_OVER_SD * a_sd and a_sd < TOM_REROUTE_MAX_SD


def _cym_attack_db(y_cym_f: np.ndarray, sr: int, t: float) -> float:
    """Fresh-strike rise (dB) of the high-passed cymbal mix: best 10ms RMS after t vs quietest before."""
    step = max(1, int(0.010 * sr))

    def _rms_at(start: float) -> float:
        i0 = max(0, int(start * sr))
        seg = y_cym_f[i0 : i0 + step]
        return float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0

    att = max(_rms_at(t + k / 1000.0) for k in range(-15, 25, 2))
    pre = min(_rms_at(t + k / 1000.0) for k in range(-60, -15, 5))
    return float(20.0 * np.log10(max(att, 1e-9) / max(pre, 1e-9)))


def _align_to_stem_attack(
    y_filt: np.ndarray,
    sr: int,
    t_init: float,
    pre_ms: float = 24.0,
    post_ms: float = 24.0,
) -> float:
    """Align onset onto rising edge via 3ms RMS envelope walk backward from local peak."""
    i0 = max(0, int((t_init - pre_ms / 1000.0) * sr))
    i1 = min(len(y_filt), int((t_init + post_ms / 1000.0) * sr))
    seg = np.abs(y_filt[i0:i1])
    if len(seg) == 0:
        return t_init

    win = max(1, int(0.003 * sr))
    if len(seg) > win:
        cs = np.cumsum(np.insert(seg.astype(np.float64) ** 2, 0, 0.0))
        env = np.sqrt(np.maximum(0.0, (cs[win:] - cs[:-win]) / win))
    else:
        env = seg

    pk_idx = int(np.argmax(env))
    loc_max = float(env[pk_idx])
    if loc_max <= 1e-7:
        return t_init

    thresh = 0.35 * loc_max
    min_guard = int(0.004 * sr)
    min_so_far = loc_max
    min_idx = pk_idx
    edge_idx = pk_idx
    for k in range(pk_idx - 1, -1, -1):
        val = float(env[k])
        if val <= thresh:
            edge_idx = k + 1
            break
        if val < min_so_far:
            min_so_far = val
            min_idx = k
        elif val > min_so_far * 1.18 and (pk_idx - k) >= min_guard:
            edge_idx = min_idx
            break
    else:
        edge_idx = min_idx

    return float((i0 + edge_idx) / sr)


def _align_kick_onset(y_click: np.ndarray, y_body: np.ndarray, sr: int, t: float) -> float:
    """Align a kick on its 1.5-8 kHz beater click; the 35-180 Hz body peaks 15-20 ms after impact."""
    click_pk = _window_peak(y_click, sr, t, 30.0, 20.0)
    if click_pk > 1e-4 and click_pk >= 0.02 * _window_peak(y_body, sr, t, 30.0, 20.0):
        return _align_to_stem_attack(y_click, sr, t, pre_ms=30.0, post_ms=20.0)
    return _align_to_stem_attack(y_body, sr, t, pre_ms=6.0, post_ms=28.0)


def _valley_rms(
    y_filt: np.ndarray,
    sr: int,
    prev_t: float,
    t: float,
    prev_guard_ms: float = 22.0,
) -> float:
    """Measure minimum 10ms RMS in the decay valley immediately preceding hit t."""
    v0 = max(0, max(int((prev_t + prev_guard_ms / 1000.0) * sr), int((t - 0.026) * sr)))
    v1 = min(len(y_filt), max(v0 + 1, int((t - 0.002) * sr)))
    step10 = max(1, int(0.010 * sr))
    if v1 - v0 >= step10:
        return min(
            float(np.sqrt(np.mean(y_filt[k : k + step10] ** 2)))
            for k in range(v0, v1 - step10 + 1, max(1, step10 // 2))
        )
    return _window_rms(y_filt, sr, t - 0.014, 10.0, 10.0)


def _suppress_decay_echoes(
    candidates: list[tuple[float, float, float, float]],
    y_filt: np.ndarray,
    sr: int,
    kind: str,
) -> list[tuple[float, float, float, float]]:
    """Reject secondary tail/decay ripple triggers shortly after real hits while preserving true doubles."""
    params = {
        "kick": (65.0, 115.0, 0.44, 1.30),
        "snare": (50.0, 80.0, 0.35, 1.25),
        "toms": (38.0, 85.0, 0.42, 1.35),
    }
    dedup_ms, echo_ms, rw_ratio, rise_ratio = params[kind]
    att_span = 0.036 if kind == "kick" else 0.028
    prev_guard_ms = 16.0 if kind == "toms" else 22.0

    kept: list[tuple[float, float, float, float]] = []
    for t, pk, rw, conf in sorted(candidates, key=lambda item: item[0]):
        if not kept:
            kept.append((t, pk, rw, conf))
            continue

        prev_t, prev_pk, prev_rw, prev_conf = kept[-1]
        dt_ms = (t - prev_t) * 1000.0
        if (kind == "kick" or trace.experimental("D05")) and 38 <= dt_ms < (echo_ms if trace.experimental("D05") else dedup_ms) and conf >= .65:
            valley = _valley_rms(y_filt, sr, prev_t, t, prev_guard_ms=14)
            attack = _window_rms(y_filt, sr, t+.009, 8, 10)
            if attack > 2.4 * max(valley, 1e-4) and rw > .18 * prev_rw:
                kept.append((t, pk, rw, conf))
                continue
        if dt_ms < dedup_ms:
            replace = (rw * (0.7 + 0.3 * conf)) > (prev_rw * (0.7 + 0.3 * prev_conf))
            loser, winner = (prev_t, t) if replace else (t, prev_t)
            trace.record("stem", loser, kind, "minimum_wait", "merged", target=trace.key("stem",winner,kind))
            if replace:
                kept[-1] = (t, pk, rw, conf)
            continue

        if dt_ms < echo_ms:
            if rw < rw_ratio * prev_rw:
                trace.record("stem",t,kind,"decay_level","rejected",rms=rw)
                continue

            # Compare peak attack energy against the valley immediately preceding this hit
            rms_pre = _valley_rms(y_filt, sr, prev_t, t, prev_guard_ms=prev_guard_ms)

            a0 = max(0, int(t * sr))
            a1 = min(len(y_filt), int((t + att_span) * sr))
            step15 = max(1, int(0.015 * sr))
            if a1 - a0 >= step15:
                rms_att = max(
                    float(np.sqrt(np.mean(y_filt[k : k + step15] ** 2)))
                    for k in range(a0, a1 - step15 + 1, max(1, step15 // 3))
                )
            else:
                rms_att = _window_rms(y_filt, sr, t + 0.013, 13.0, 13.0)

            # High-ratio (>= 0.65) alternating hits only fail if they lack a clear attack above the valley.
            if rms_att < rise_ratio * max(rms_pre, 1e-4) and (rw < 0.65 * prev_rw or dt_ms < 82.0):
                trace.record("stem",t,kind,"no_new_attack","rejected",attack=rms_att,valley=rms_pre)
                continue

        kept.append((t, pk, rw, conf))
    return kept


def _active_peak_p95(y_raw: np.ndarray, sr: int, active_intervals: list[tuple[float, float]]) -> float:
    """Compute the 95th percentile of 50ms block peaks across active drum intervals."""
    step_50ms = max(1, int(0.050 * sr))
    peaks_50ms: list[float] = []
    for t0, t1 in active_intervals:
        s0 = max(0, int(t0 * sr))
        s1 = min(len(y_raw), int(t1 * sr))
        for k in range(s0, s1 - step_50ms + 1, step_50ms):
            pk_50 = float(np.max(np.abs(y_raw[k : k + step_50ms])))
            if pk_50 > 1e-5:
                peaks_50ms.append(pk_50)
    return float(np.percentile(peaks_50ms, 95)) if peaks_50ms else 0.0


def _detect_stem_onsets(
    y_filt: np.ndarray,
    y_raw: np.ndarray,
    sr: int,
    fmin: float,
    fmax: float,
    wait_ms: float,
    delta_quantile: float,
    min_abs_peak: float,
    active_intervals: list[tuple[float, float]],
    n_mels: int = 32,
    peak_floor_ratio: float = 0.14,
    env_max_ratio: float = 0.055,
    min_local_rms_db: Optional[float] = None,
) -> list[tuple[float, float, float]]:
    """Detect precise onset times within active bars using band-limited spectral flux."""
    if len(y_filt) < sr // 4 or not active_intervals:
        return []

    env = librosa.onset.onset_strength(
        y=y_filt,
        sr=sr,
        hop_length=HOP_ONSET,
        fmin=fmin,
        fmax=min(fmax, sr * 0.48),
        n_mels=n_mels,
        aggregate=np.mean,
    )
    if np.max(env) <= 1e-7:
        return []

    # Compute threshold strictly over active drum regions so long tacet intro/outro don't skew percentiles
    active_mask = np.zeros(len(env), dtype=bool)
    for t0, t1 in active_intervals:
        f0 = max(0, int(t0 * sr / HOP_ONSET))
        f1 = min(len(env), int(t1 * sr / HOP_ONSET))
        active_mask[f0:f1] = True

    active_env = env[active_mask]
    if len(active_env) < 10 or np.max(active_env) <= 1e-7:
        return []

    # Stem-adaptive amplitude floor from 50ms active-region peaks
    stem_p95 = _active_peak_p95(y_raw, sr, active_intervals)
    eff_min_peak = max(min_abs_peak, peak_floor_ratio * stem_p95)

    nonzero_env = active_env[active_env > np.max(active_env) * 0.03]
    ref_val = float(np.percentile(nonzero_env, delta_quantile)) if len(nonzero_env) > 10 else float(np.max(active_env) * 0.2)
    delta = max(ref_val * 0.35, float(np.max(active_env)) * env_max_ratio)

    wait_frames = max(2, int((wait_ms / 1000.0) * sr / HOP_ONSET))
    win_avg = max(8, int(0.18 * sr / HOP_ONSET))
    peaks = librosa.util.peak_pick(
        env,
        pre_max=max(2, int(0.012 * sr / HOP_ONSET)),
        post_max=max(2, int(0.012 * sr / HOP_ONSET)),
        pre_avg=win_avg,
        post_avg=win_avg,
        delta=delta,
        wait=wait_frames,
    )

    results: list[tuple[float, float, float]] = []
    for f in peaks:
        if not active_mask[f]:
            continue
        t_coarse = float(f * HOP_ONSET / sr)
        t_refined = _align_to_stem_attack(y_filt, sr, t_coarse, pre_ms=18.0, post_ms=10.0)

        if min_local_rms_db is not None:
            loc_rms = _window_rms(y_raw, sr, t_refined, 100.0, 100.0)
            if 20.0 * np.log10(loc_rms + 1e-9) < min_local_rms_db:
                continue

        peak = _window_peak(y_raw, sr, t_refined, 5.0, 25.0)
        if peak < eff_min_peak:
            continue
        rms_w = _window_rms(y_raw, sr, t_refined, 5.0, 28.0)
        # Deduplicate if refinement collapsed two adjacent detections within wait_ms
        if results and (t_refined - results[-1][0]) < (wait_ms * 0.85 / 1000.0):
            if rms_w > results[-1][2]:
                results[-1] = (t_refined, peak, rms_w)
            continue
        results.append((t_refined, peak, rms_w))

    return results


def _has_concurrent_hit(t: float, times: list[float], tol_sec: float) -> bool:
    if not times:
        return False
    idx = np.searchsorted(times, t)
    for j in (idx - 1, idx):
        if 0 <= j < len(times) and abs(times[j] - t) <= tol_sec:
            return True
    return False


def _estimate_tom_f0(y_toms: np.ndarray, sr: int, t: float) -> tuple[float, float]:
    """Estimate damped tom membrane fundamental frequency (65–320 Hz) via zero-padded FFT."""
    i0 = max(0, int((t + 0.008) * sr))
    i1 = min(len(y_toms), int((t + 0.078) * sr))
    seg = y_toms[i0:i1]
    if len(seg) < 256:
        return 140.0, 0.3

    win = np.hanning(len(seg))
    spec = np.abs(np.fft.rfft(seg * win, n=8192))
    freqs = np.fft.rfftfreq(8192, d=1.0 / sr)
    mask = (freqs >= 65.0) & (freqs <= 320.0)
    band_spec = spec[mask]
    band_freqs = freqs[mask]
    if len(band_spec) < 5 or np.max(band_spec) <= 1e-8:
        return 140.0, 0.3

    pk = int(np.argmax(band_spec))
    f0_peak = float(band_freqs[pk])
    # Guard against picking the 2nd harmonic instead of the true Floor Tom fundamental
    half_f = f0_peak * 0.5
    if f0_peak >= 130.0 and half_f >= 65.0:
        sub_mask = (band_freqs >= half_f - 12.0) & (band_freqs <= half_f + 12.0)
        if np.any(sub_mask):
            sub_indices = np.flatnonzero(sub_mask)
            sub_local_pk = int(np.argmax(band_spec[sub_indices]))
            if float(band_spec[sub_indices[sub_local_pk]]) >= 0.45 * float(band_spec[pk]):
                pk = int(sub_indices[sub_local_pk])

    f0 = float(band_freqs[pk])
    # Parabolic interpolation around peak bin
    if 0 < pk < len(band_spec) - 1:
        y0, y1, y2 = band_spec[pk - 1], band_spec[pk], band_spec[pk + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            shift = 0.5 * (y0 - y2) / denom
            df = float(band_freqs[1] - band_freqs[0])
            f0 = float(band_freqs[pk] + np.clip(shift, -0.5, 0.5) * df)

    prominence = float(band_spec[pk] / (np.median(band_spec) + 1e-8))
    conf = float(np.clip((prominence - 2.0) / 10.0, 0.35, 1.0))
    return f0, conf


def _assign_tom_voices(tom_hits: list[RawHit]) -> None:
    """Cluster tom hits per song by log2(F0) into T1 / T2 / FT."""
    if not tom_hits:
        return

    def _fallback_label(f0: float) -> VoiceCode:
        if f0 > 165.0:
            return "T1"
        if f0 >= 115.0:
            return "T2"
        return "FT"

    if len(tom_hits) < 6:
        for h in tom_hits:
            h.voice = _fallback_label(h.f0_hz or 140.0)
        return

    log_f = np.log2(np.array([max(65.0, h.f0_hz or 140.0) for h in tom_hits], dtype=np.float64)).reshape(-1, 1)

    best_k = 1
    best_labels = np.zeros(len(tom_hits), dtype=int)
    best_centers = np.array([float(np.mean(log_f))])

    for k in (3, 2):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(log_f)
        counts = np.bincount(labels, minlength=k)
        if np.min(counts) < 2:
            continue
        centers = np.sort(km.cluster_centers_.ravel())
        min_gap_semitones = float(np.min(np.diff(centers)) * 12.0)
        if min_gap_semitones >= 2.5:
            best_k = k
            best_labels = labels
            best_centers = km.cluster_centers_.ravel()
            break

    if best_k == 1:
        for h in tom_hits:
            h.voice = _fallback_label(h.f0_hz or 140.0)
        return

    # Sort clusters descending in frequency (highest pitch = T1, lowest = FT)
    order = np.argsort(-best_centers)  # descending
    sorted_hz = 2.0 ** best_centers[order]

    if best_k == 3:
        cluster_to_voice = {int(order[0]): "T1", int(order[1]): "T2", int(order[2]): "FT"}
    else:
        hi_hz, lo_hz = float(sorted_hz[0]), float(sorted_hz[1])
        if lo_hz < 118.0 and hi_hz > 155.0:
            names = ("T1", "FT")
        elif hi_hz < 165.0:
            names = ("T2", "FT")
        else:
            names = ("T1", "T2")
        cluster_to_voice = {int(order[0]): names[0], int(order[1]): names[1]}

    for h, lbl in zip(tom_hits, best_labels):
        h.voice = cluster_to_voice[int(lbl)]  # type: ignore[assignment]


def _compute_cymbal_sustain_and_body(
    y_hc: np.ndarray, sr: int, t: float, next_t: float
) -> tuple[float, float]:
    """Compute cymbal sustain ratio [110..260ms]/[0..60ms] and mid/high body ratio."""
    next_gap = max(0.08, next_t - t)
    win_end = t + min(0.260, max(0.145, next_gap - 0.015))
    r_early = _window_rms(y_hc, sr, t + 0.030, 30.0, 30.0)
    l0 = max(0, int((t + 0.110) * sr))
    l1 = min(len(y_hc), int(win_end * sr))
    r_late = float(np.sqrt(np.mean(y_hc[l0:l1] ** 2))) if l1 > l0 else 0.0
    sustain = r_late / max(r_early, 1e-8)

    s0 = max(0, int(t * sr))
    s1 = min(len(y_hc), int((t + 0.150) * sr))
    seg = y_hc[s0:s1]
    lo_hi = 0.0
    if len(seg) >= 512:
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
        e_low = float(np.sum(spec[(freqs >= 1500.0) & (freqs < 5000.0)]))
        e_hi = float(np.sum(spec[(freqs >= 5500.0) & (freqs < 14000.0)]))
        lo_hi = e_low / max(e_hi, 1e-12)
    return float(sustain), float(lo_hi)


def swell_envelope_db(env_db: np.ndarray) -> np.ndarray:
    """Condition a 50 ms cymbal envelope for crescendo-roll detection.

    Isolated drum recordings have digital silence (-180 dB) before a roll and stroke-to-stroke dips during
    it; separated stems are smeared smooth. A -100 dB floor plus a causal 2-frame max-hold fills the dips
    but keeps sudden rises sudden, so a crash attack is still rejected as a swell.
    """
    floored = np.maximum(np.asarray(env_db, dtype=np.float64), -100.0)
    held = floored.copy()
    held[1:] = np.maximum(floored[1:], floored[:-1])
    return held


def _detect_cymbal_rolls(
    audio: dict[str, np.ndarray],
    bar_frames: list[dict],
    sr: int,
) -> tuple[list[RawHit], list[tuple[float, float]], set[int]]:
    """Detect crescendo cymbal swells (Crash Roll / Roll Cym) using causal filtering."""
    cym_mix = _bandpass(audio["hh"] + audio["crash"] + audio["ride"], sr, 1500.0, 14000.0, causal=True)
    hop = int(0.050 * sr)
    n_frames = max(0, (len(cym_mix) - hop) // hop + 1)
    if n_frames < 14:
        return [], [], set()

    env_db = swell_envelope_db(
        np.array(
            [
                20.0 * np.log10(float(np.sqrt(np.mean(cym_mix[k * hop : k * hop + hop] ** 2))) + 1e-9)
                for k in range(n_frames)
            ],
            dtype=np.float64,
        )
    )
    times = np.arange(n_frames, dtype=np.float64) * 0.050

    raw_swells: list[tuple[float, float, float]] = []
    for end_i in range(14, n_frames):
        if env_db[end_i] < -50.0:
            continue
        for win in (14, 18, 22, 26, 30):
            st_i = max(0, end_i - win)
            seg = env_db[st_i : end_i + 1]
            if len(seg) < 14:
                continue
            rise = float(seg[-1] - seg[0])
            req_rise = 18.0 if seg[0] < -60.0 else 15.0
            req_end = -50.0 if seg[0] < -60.0 else -42.0
            if rise < req_rise or float(seg[-1]) < req_end:
                continue
            # Require sustained audible swell body 150ms before peak and forbid sudden single-frame jumps
            if float(seg[-4] - seg[0]) < 8.0 or float(seg[-4]) < -62.0:
                continue
            diffs = np.diff(seg)
            if float(np.max(diffs)) >= 9.5 or float(np.min(diffs)) <= -3.5:
                continue
            pos_frac = float(np.mean(diffs > -1.5))
            corr = float(np.corrcoef(np.arange(len(seg)), seg)[0, 1]) if np.std(seg) > 1e-3 else 0.0
            mid_rise = float(seg[len(seg) // 2] - seg[0])
            if pos_frac >= 0.72 and corr >= 0.88 and mid_rise >= 5.0:
                raw_swells.append((float(times[st_i]), float(times[end_i]), rise))
                break

    # Deduplicate overlapping swells keeping strongest/widest
    swells: list[tuple[float, float, float]] = []
    for sw in raw_swells:
        if not swells or sw[0] > swells[-1][1] + 0.4:
            swells.append(sw)
        elif sw[2] > swells[-1][2] or (sw[1] - sw[0]) > (swells[-1][1] - swells[-1][0]):
            swells[-1] = sw

    rc_hits: list[RawHit] = []
    rc_intervals: list[tuple[float, float]] = []
    rc_bars: set[int] = set()
    y_hc = audio["hh"] + audio["crash"]

    for t_start, t_end, _ in swells:
        # A roll leads into a downbeat; whatever the window caught after the next active downbeat is crash sustain.
        next_downbeat = next(
            (bf["start_sec"] for bf in bar_frames if not bf["is_tacet"] and t_start + 0.5 < bf["start_sec"] < t_end),
            None,
        )
        if next_downbeat is not None:
            t_end = next_downbeat
        matching_bars = [
            bf for bf in bar_frames if bf["end_sec"] > t_start + 0.15 and bf["start_sec"] < t_end - 0.08
        ]
        if not matching_bars:
            continue

        # Assign to primary bar covering the main swell body (avoid bleeding past bar end into next Crash)
        primary_bf = max(
            matching_bars,
            key=lambda bf: min(t_end, bf["end_sec"]) - max(t_start, bf["start_sec"]),
        )
        if primary_bf["is_tacet"]:
            # A swell in a silent bar right before the drums enter is a lead-in roll (Stage 2 can miss it on an
            # isolated drum track); anywhere else it is not a drum part.
            idx_bf = bar_frames.index(primary_bf)
            if idx_bf + 1 >= len(bar_frames) or bar_frames[idx_bf + 1]["is_tacet"]:
                continue
            primary_bf.update(is_tacet=False, feel="standard", dynamics="mp", has_cymbal_roll=True)
        bar_cap = primary_bf["end_sec"] - 0.08
        clipped_end = min(t_end, bar_cap)
        if clipped_end <= t_start + 0.25:
            continue

        rc_bars.add(primary_bf["bar"])
        rc_intervals.append((t_start, clipped_end))

        # Place RC hits on beats covered by the swell (or midpoint + tail inside bar)
        covered_beats = [
            bt for bt in primary_bf["beat_times"] if (t_start - 0.05) <= bt <= clipped_end
        ]
        if not covered_beats:
            covered_beats = [t_start + 0.55 * (clipped_end - t_start), clipped_end - 0.04]
        elif len(covered_beats) == 1 and (clipped_end - covered_beats[0]) > 0.28:
            covered_beats.append(min(clipped_end - 0.03, covered_beats[0] + 0.34))

        n_pts = len(covered_beats)
        for idx_b, bt in enumerate(covered_beats):
            vel = int(round(68 + (40 * idx_b / max(1, n_pts - 1)))) if n_pts > 1 else 96
            pk = _window_peak(y_hc, sr, bt, 20.0, 40.0)
            rw = _window_rms(y_hc, sr, bt, 20.0, 40.0)
            rc_hits.append(RawHit("crash", "RC", float(bt), pk, rw, vel, confidence=0.90))

    return rc_hits, rc_intervals, rc_bars


def _hihat_decay_metrics(
    y_hh: np.ndarray,
    sr: int,
    t: float,
    next_t: float,
) -> tuple[float, float, float, float]:
    """Compute (centroid_hz, peak, decay_ms, tail_ratio) for a hi-hat strike."""
    max_look = min(0.32, max(0.06, next_t - t - 0.015))
    i0 = max(0, int(t * sr))
    i1 = min(len(y_hh), int((t + max_look) * sr))
    seg = y_hh[i0:i1]
    if len(seg) < int(0.05 * sr):
        return 5000.0, 0.0, -1.0, 0.0

    # Spectral centroid for foot chick vs stick
    win_spec = seg[: min(len(seg), int(0.04 * sr))]
    freqs = np.fft.rfftfreq(len(win_spec), d=1.0 / sr)
    mag = np.abs(np.fft.rfft(win_spec * np.hanning(len(win_spec))))
    centroid = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-8))
    peak = float(np.max(np.abs(seg[: int(0.025 * sr)])))

    # 10ms RMS decay curve
    step = int(0.010 * sr)
    rms_frames = [
        float(np.sqrt(np.mean(seg[k : k + step] ** 2)))
        for k in range(0, len(seg) - step + 1, step)
    ]
    if len(rms_frames) < 4:
        return centroid, peak, 0.0, 0.0

    peak_rms = max(rms_frames[:3]) + 1e-8
    thresh_12db = peak_rms * 0.251  # -12 dB
    decay_ms = len(rms_frames) * 10.0
    for frame_i, val in enumerate(rms_frames[2:], start=2):
        if val < thresh_12db:
            decay_ms = frame_i * 10.0
            break

    tail_ratio = (
        float(np.mean(rms_frames[8:16]) / peak_rms) if len(rms_frames) >= 16 else (decay_ms / 400.0)
    )
    return centroid, peak, decay_ms, tail_ratio


def _classify_hihat(
    y_hh: np.ndarray,
    sr: int,
    onset_times: list[float],
    idx: int,
    med_peak: float,
    sustain: float,
) -> VoiceCode:
    t = onset_times[idx]
    next_t = onset_times[idx + 1] if idx + 1 < len(onset_times) else (t + 0.45)
    centroid, peak, decay_ms, tail_ratio = _hihat_decay_metrics(y_hh, sr, t, next_t)
    if decay_ms < 0.0:
        return "HH"
    if peak < 0.34 * med_peak and centroid < 3600.0:
        return "HF"
    if decay_ms == 0.0:
        return "HH"

    if ((decay_ms > 155.0 or tail_ratio > 0.32) and sustain >= 0.58) or (
        decay_ms >= 185.0 and tail_ratio >= 0.45 and sustain >= 0.44
    ):
        return "HO"
    return "HH"


def _spectral_centroid(y: np.ndarray, sr: int, t: float, a_ms: float = 5.0, b_ms: float = 60.0) -> float:
    seg = y[max(0, int((t + a_ms / 1000.0) * sr)) : max(0, int((t + b_ms / 1000.0) * sr))]
    if len(seg) < 512:
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=4096)) ** 2
    freqs = np.fft.rfftfreq(4096, d=1.0 / sr)
    band = (freqs >= 1000.0) & (freqs <= 16000.0)
    tot = float(np.sum(spec[band]))
    return float(np.sum(freqs[band] * spec[band]) / tot) if tot > 1e-20 else 0.0


def _classify_ride(y_ride: np.ndarray, sr: int, t: float) -> VoiceCode:
    i0 = max(0, int((t + 0.003) * sr))
    i1 = min(len(y_ride), int((t + 0.065) * sr))
    seg = y_ride[i0:i1]
    if len(seg) < 512:
        return "RD"

    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=4096))
    freqs = np.fft.rfftfreq(4096, d=1.0 / sr)
    band = spec[(freqs >= 2000.0) & (freqs <= 6200.0)]
    if len(band) < 16 or np.median(band) <= 1e-8:
        return "RD"

    top3 = float(np.mean(np.sort(band)[-5:]))
    med = float(np.median(band))
    peakiness = top3 / med
    geo_mean = float(np.exp(np.mean(np.log(band + 1e-8))))
    flatness = geo_mean / (float(np.mean(band)) + 1e-8)

    if peakiness > 14.0 and flatness < 0.22:
        return "RB"
    return "RD"


def _scale_velocity(peak: float, ref_p90: float, min_vel: int = 42, max_vel: int = 124) -> int:
    if ref_p90 <= 1e-8:
        return 90
    ratio = float(np.clip(peak / ref_p90, 0.15, 1.2))
    vel = int(round(min_vel + (max_vel - min_vel) * (ratio / 1.2) ** 0.7))
    return int(np.clip(vel, 1, 127))


def _limit_slot_limbs(events: list[HitEvent]) -> list[HitEvent]:
    """Enforce 4-limb playability: max 2 upper-body + max 2 lower-body voices per time slot."""
    if not events:
        return []
    # Deduplicate same voice keeping highest velocity * confidence
    by_voice: dict[str, HitEvent] = {}
    for ev in events:
        prev = by_voice.get(ev.v)
        if prev is None or (ev.vel * ev.confidence) > (prev.vel * prev.confidence):
            by_voice[ev.v] = ev

    deduped = list(by_voice.values())
    upper = [e for e in deduped if e.v in UPPER_VOICES]
    lower = [e for e in deduped if e.v in LOWER_VOICES]

    # Single-cymbal exclusivity per time slot (except deliberate double-crash CR + CR2).
    upper_cyms = [e for e in upper if e.v in UPPER_CYMBAL_VOICES]
    if len(upper_cyms) >= 2:
        cym_names = {e.v for e in upper_cyms}
        if cym_names != {"CR", "CR2"}:
            best_cym = max(
                upper_cyms,
                key=lambda e: (VOICE_PRIORITY.get(e.v, 50) + 25.0 * e.confidence + 0.1 * e.vel),
            )
            keep_cyms = {best_cym.v}
            if best_cym.v == "CR" and "CR2" in cym_names:
                keep_cyms.add("CR2")
            upper = [e for e in upper if e.v not in UPPER_CYMBAL_VOICES or e.v in keep_cyms]

    if len(upper) > 2:
        upper.sort(
            key=lambda e: (VOICE_PRIORITY.get(e.v, 50) + 25.0 * e.confidence + 0.1 * e.vel),
            reverse=True,
        )
        upper = upper[:2]
    if len(lower) > 2:
        lower.sort(key=lambda e: (VOICE_PRIORITY.get(e.v, 50) + 20.0 * e.confidence), reverse=True)
        lower = lower[:2]

    if trace.enabled():
        for e in events:
            if any(e is k for k in upper+lower):
                continue
            winner = by_voice[e.v]
            merged = winner is not e
            trace.record("hit",e.time_sec or 0,e.v,"quantize_same_voice" if merged else "limb_limit",
                         "merged" if merged else "rejected",
                         target=trace.key("hit", winner.time_sec or 0,winner.v) if merged else None)
    return upper + lower


CORE_FAMILY: dict[str, str] = {"BD": "k", "SD": "s", "SR": "s", "T1": "t", "T2": "t", "FT": "t"}


def _joint_grid(items):
    """Choose the cheapest grid that preserves well-separated repeated strikes."""
    offsets = [max(0.,off) for off,_ in items]
    def penalty(div):
        slots = [min(div-1,round(off*div)) for off in offsets]
        distinct = {(slot,h.voice) for slot,(_,h) in zip(slots,items)}
        collisions = len(items)-len(distinct)
        error = sum((t-i/div)**2 for t,i in zip(offsets,slots))
        # Prefer 16ths on sparse or ambiguous evidence.
        return error + collisions * .022 + {4:0, 3:.004, 6:.009, 8:.010}[div]
    if len(items) < 2:
        return None
    div = min((4,3,6,8), key=penalty)
    return div if div != 4 else None


def _quantize_bars(
    hits: list[RawHit],
    bar_frames: list[dict],
    beats_per_bar: int,
) -> list[BarData]:
    """Quantize raw stem hits onto dynamic per-bar 16th/tuplet grids with limb constraints."""
    limb_grid = trace.experimental("D05")
    hits_sorted = sorted(hits, key=lambda h: h.time_sec)
    n_slots = beats_per_bar * 4

    # Map every hit to (bar_idx, beat_pos_in_bar)
    bar_hit_buckets: list[list[tuple[float, RawHit]]] = [[] for _ in range(len(bar_frames))]
    b_idx = 0
    for h in hits_sorted:
        t = h.time_sec
        trace.record("hit",t,h.voice,"fusion","passed",stem=h.stem,rms=h.rms_win,peak=h.peak,confidence=h.confidence)
        while b_idx < len(bar_frames) - 1:
            bf_cur = bar_frames[b_idx]
            slot_dur = max(0.04, (bf_cur["end_sec"] - bf_cur["start_sec"]) / max(n_slots, 1))
            advance_margin = min(0.045, 0.40 * slot_dur)
            if limb_grid:
                advance_margin = min(.032, .055 * slot_dur * 4)
            if t >= bf_cur["end_sec"] - advance_margin:
                b_idx += 1
            else:
                break
        bf = bar_frames[b_idx]
        if bf["is_tacet"]:
            trace.record("hit",t,h.voice,"tacet","rejected")
            continue
        if t < bf["start_sec"] - 0.065 or t > bf["end_sec"] + 0.055:
            trace.record("hit",t,h.voice,"out_of_bar","rejected")
            continue

        bts = bf["beat_times"] + [bf["end_sec"]]
        # Find enclosing beat inside this bar
        beat_pos = 0.0
        for k in range(len(bts) - 1):
            t0, t1 = bts[k], bts[k + 1]
            if k == 0 and t < t0:
                beat_pos = max(-0.12, (t - t0) / max(t1 - t0, 1e-4))
                break
            if t0 <= t <= t1 or k == len(bts) - 2:
                beat_pos = k + (t - t0) / max(t1 - t0, 1e-4)
                break

        # Route hits landing cleanly on the next bar's downbeat edge (time-capped to keep 32nd pickups)
        last_beat_dur = max(bf["end_sec"] - bf["beat_times"][-1], 0.2) if bf["beat_times"] else 0.5
        carry_beats = min(.055, .032/last_beat_dur) if limb_grid else min(0.16, 0.055 / last_beat_dur)
        if (
            beat_pos >= beats_per_bar - carry_beats
            and b_idx + 1 < len(bar_frames)
            and not bar_frames[b_idx + 1]["is_tacet"]
        ):
            bar_hit_buckets[b_idx + 1].append((0.0, h))
            continue

        beat_pos = float(np.clip(beat_pos, 0.0, beats_per_bar - 0.01))
        bar_hit_buckets[b_idx].append((beat_pos, h))

    bars_out: list[BarData] = []
    for idx, bf in enumerate(bar_frames):
        if bf["is_tacet"]:
            bars_out.append(
                BarData(
                    bar=bf["bar"],
                    start_sec=round(bf["start_sec"], 4),
                    end_sec=round(bf["end_sec"], 4),
                    beat_times=[round(x, 4) for x in bf["beat_times"]],
                    local_bpm=bf["local_bpm"],
                    is_tacet=True,
                    feel="tacet",
                    dynamics=bf["dynamics"],
                    confidence=1.0,
                    needs_review=False,
                    grid_16=[[] for _ in range(n_slots)],
                    tuplets=[],
                    cue="",
                    section_code=bf.get("section_code"),
                )
            )
            continue

        grid_16: list[list[HitEvent]] = [[] for _ in range(n_slots)]
        tuplets: list[TupletGroup] = []
        snap_errors: list[float] = []
        hit_confs: list[float] = []

        bucket = bar_hit_buckets[idx]
        avg_beat_dur = max((bf["end_sec"] - bf["start_sec"]) / max(beats_per_bar, 1), 0.2)
        beat_snap = min(0.06, 0.038 / avg_beat_dur)
        bts_bar = bf["beat_times"] + [bf["end_sec"]]
        # Group hits by nearest beat [0..beats_per_bar-1]
        by_beat: dict[int, list[tuple[float, RawHit]]] = {b: [] for b in range(beats_per_bar)}
        for bp, h in bucket:
            b = int(np.clip(np.floor(bp + beat_snap), 0, beats_per_bar - 1))
            by_beat[b].append((bp - b, h))

        for b in range(beats_per_bar):
            beat_items = by_beat[b]
            if not beat_items:
                continue

            beat_dur = (bts_bar[b + 1] - bts_bar[b]) if (b + 1 < len(bts_bar)) else avg_beat_dur
            upper_offsets = sorted(off for off, h in beat_items if h.voice in UPPER_VOICES)
            # Cluster distinct rhythmic timepoints (> 0.055 beats apart)
            distinct_pts: list[float] = []
            for off in upper_offsets:
                if not distinct_pts or (off - distinct_pts[-1]) > 0.055:
                    distinct_pts.append(off)

            chosen_div: Optional[int] = None
            if len(distinct_pts) >= 3:
                pts = np.array(distinct_pts, dtype=np.float64)
                g16 = np.array([0.0, 0.25, 0.5, 0.75])
                g3 = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0])
                g6 = np.array([k / 6.0 for k in range(6)])

                e16 = np.min(np.abs(pts[:, None] - g16[None, :]), axis=1)
                e3 = np.min(np.abs(pts[:, None] - g3[None, :]), axis=1)
                e6 = np.min(np.abs(pts[:, None] - g6[None, :]), axis=1)

                mean_16 = float(np.mean(e16))
                if len(distinct_pts) >= 5:
                    occ_6 = {int(np.clip(round(float(p) * 6.0), 0, 5)) for p in pts}
                    mean_6 = float(np.mean(e6))
                    max_6 = float(np.max(e6))
                    if len(occ_6) >= 5 and mean_6 < 0.55 * max(mean_16, 1e-4) and max_6 < 0.09:
                        chosen_div = 6
                if chosen_div is None and len(distinct_pts) == 3:
                    occ_3 = {int(np.clip(round(float(p) * 3.0), 0, 2)) for p in pts}
                    mean_3 = float(np.mean(e3))
                    max_3 = float(np.max(e3))
                    if len(occ_3) == 3 and mean_3 < 0.55 * max(mean_16, 1e-4) and max_3 < 0.10:
                        chosen_div = 3

            if chosen_div is None and beat_dur >= 0.48:
                core_pts = [
                    (off, CORE_FAMILY[h.voice])
                    for off, h in beat_items
                    if h.voice in CORE_FAMILY
                ]
                for off, fam in core_pts:
                    sub_8 = int(round(off * 8.0))
                    if sub_8 in (1, 3, 5, 7) and abs(off - sub_8 / 8.0) <= 0.058:
                        if any(
                            other_fam == fam and 0.055 <= abs(other_off - off) <= 0.155
                            for other_off, other_fam in core_pts
                        ):
                            chosen_div = 8
                            break

            if chosen_div is None and repeated_strokes(beat_items, beat_dur):
                chosen_div = 8
            if limb_grid:
                chosen_div = _joint_grid(beat_items)

            if chosen_div in (3, 6, 8):
                tup_slots: list[list[HitEvent]] = [[] for _ in range(chosen_div)]
                for off, h in beat_items:
                    slot = int(np.clip(round(off * chosen_div), 0, chosen_div - 1))
                    err = abs(off - slot / chosen_div)
                    snap_errors.append(err)
                    hit_confs.append(h.confidence)
                    tup_slots[slot].append(
                        HitEvent(
                            v=h.voice,
                            vel=h.vel,
                            time_sec=round(h.time_sec, 4),
                            confidence=round(h.confidence, 3),
                        )
                    )
                tup_slots = [_limit_slot_limbs(s) for s in tup_slots]
                tuplets.append(TupletGroup(beat=b, division=chosen_div, hits=tup_slots))
            else:
                for off, h in beat_items:
                    sub = int(round(off * 4.0))
                    err = abs(off - sub / 4.0)
                    snap_errors.append(err)
                    hit_confs.append(h.confidence)
                    slot_idx = int(np.clip(b * 4 + sub, 0, n_slots - 1))
                    grid_16[slot_idx].append(
                        HitEvent(
                            v=h.voice,
                            vel=h.vel,
                            time_sec=round(h.time_sec, 4),
                            confidence=round(h.confidence, 3),
                        )
                    )

        # A late sixteenth may round to the following downbeat. If that beat
        # uses a tuplet, its regular slots are hidden by notation and the editor.
        for group in tuplets:
            index = 4 * group.beat
            if grid_16[index]:
                group.hits[0] = _limit_slot_limbs(group.hits[0] + grid_16[index])
                grid_16[index] = []
        grid_16 = [_limit_slot_limbs(s) for s in grid_16]

        # Compute bar confidence & review flag
        mean_err = float(np.mean(snap_errors)) if snap_errors else 0.0
        mean_hit_conf = float(np.mean(hit_confs)) if hit_confs else 0.9
        tightness = max(0.0, 1.0 - min(1.0, mean_err / 0.25))
        bar_conf = round(float(np.clip(0.5 * tightness + 0.5 * mean_hit_conf, 0.0, 1.0)), 3)

        all_bar_events = [e for s in grid_16 for e in s] + [
            e for tg in tuplets for s in tg.hits for e in s
        ]
        tom_count = sum(1 for e in all_bar_events if e.v in ("T1", "T2", "FT"))
        has_rc = any(e.v == "RC" for e in all_bar_events)
        cr_count = sum(1 for e in all_bar_events if e.v == "CR")
        has_cr2 = any(e.v == "CR2" for e in all_bar_events)

        real_tuplets = [t for t in tuplets if t.division in (3, 6)]
        # A lone 32nd kick double is a groove figure, not a fill worth a cue.
        has_32nd_fill = any(
            t.division == 8
            and sum(1 for sl in t.hits if any(e.v in ("SD", "SR", "SG", "T1", "T2", "FT") for e in sl)) >= 2
            for t in tuplets
        )

        review_reasons: list[str] = []
        if len(all_bar_events) < len(bucket):
            review_reasons.append("同格擊點已合併，請覆核")
        if tom_count >= 3:
            review_reasons.append("桶鼓過門小節")
        if real_tuplets:
            review_reasons.append("三連音/六連音")
        if bar_conf < 0.72:
            review_reasons.append("節奏對齊信心偏低")

        cues: list[str] = []
        if bf.get("has_cymbal_roll") or has_rc:
            cues.append("Crash Roll / 鈸漸強")
        if has_cr2:
            cues.append("雙 Crash 收尾 (Let Ring)")
        elif cr_count >= 4:
            cues.append("Crash Wash")
        if real_tuplets:
            cues.append("六連音過門" if any(t.division == 6 for t in real_tuplets) else "三連音過門")
        elif tom_count >= 3:
            cues.append("桶鼓過門")
        elif has_32nd_fill:
            cues.append("32分音符過門")
        cue = " · ".join(cues)

        bars_out.append(
            BarData(
                bar=bf["bar"],
                start_sec=round(bf["start_sec"], 4),
                end_sec=round(bf["end_sec"], 4),
                beat_times=[round(x, 4) for x in bf["beat_times"]],
                local_bpm=bf["local_bpm"],
                is_tacet=False,
                feel=bf["feel"],
                dynamics=bf["dynamics"],
                confidence=bar_conf,
                needs_review=bool(review_reasons),
                review_reason=" / ".join(review_reasons),
                grid_16=grid_16,
                tuplets=tuplets,
                cue=cue,
                section_code=bf.get("section_code"),
            )
        )

    review_risks(bars_out)
    trace.grid_snapshot(bars_out,"quantized")
    return bars_out


def _enrich_sections(sections: list[SectionInfo], bars: list[BarData]) -> None:
    """Populate each section's primary_cymbal and concise musical note from transcribed bars."""
    bar_by_num = {b.bar: b for b in bars}
    cym_labels = {
        "HH": "Closed HH",
        "HO": "Open HH",
        "HS": "Half-open HH",
        "RD": "Ride 鈸面",
        "RB": "Ride Bell",
        "CR": "Crash Wash",
    }

    for sec in sections:
        sec_bars = [bar_by_num[n] for n in range(sec.start_bar, sec.end_bar + 1) if n in bar_by_num]
        if not sec_bars or all(b.is_tacet for b in sec_bars):
            sec.primary_cymbal = "Tacet (無鼓)"
            sec.note = f"無鼓段落（共 {len(sec_bars)} 小節）"
            continue

        cym_counts: dict[str, int] = {}
        fill_bars: list[int] = []
        roll_bars: list[int] = []
        crash_hits_total = 0
        for b in sec_bars:
            events = [e for s in b.grid_16 for e in s] + [
                e for tg in b.tuplets for s in tg.hits for e in s
            ]
            # Exclude beat 1 crash accent from dominating primary cymbal count unless section has many crashes
            for slot_idx, s in enumerate(b.grid_16):
                for e in s:
                    if e.v in ("HH", "HO", "HS", "RD", "RB"):
                        cym_counts[e.v] = cym_counts.get(e.v, 0) + 1
                    elif e.v == "CR":
                        crash_hits_total += 1
                        if slot_idx != 0:
                            cym_counts["CR"] = cym_counts.get("CR", 0) + 1
            if any(e.v in ("T1", "T2", "FT") for e in events) or b.tuplets:
                fill_bars.append(b.bar)
            if any(e.v == "RC" for e in events):
                roll_bars.append(b.bar)

        if cym_counts:
            top_cym = max(cym_counts.items(), key=lambda kv: kv[1])[0]
            base_cym = cym_labels.get(top_cym, top_cym)
            if top_cym != "CR" and crash_hits_total >= max(2, len(sec_bars) // 3):
                sec.primary_cymbal = f"Crash + {base_cym}"
            else:
                sec.primary_cymbal = base_cym
        elif roll_bars:
            sec.primary_cymbal = "Crash Roll (鈸漸強)"
        else:
            sec.primary_cymbal = "Crash / 強音"

        feel_txt = "Half-Time 半拍感" if sec.feel == "half_time" else "標準 2/4 拍律動"
        roll_txt = f"；Roll Cym Bar {', '.join(str(x) for x in roll_bars[:3])}" if roll_bars else ""
        fill_txt = (
            f"；過門小節 Bar {', '.join(str(x) for x in fill_bars[:4])}"
            if fill_bars
            else ""
        )
        sec.note = f"{feel_txt}{roll_txt}{fill_txt}"


def _in_active_intervals(t: float, active_intervals: list[tuple[float, float]]) -> bool:
    for t0, t1 in active_intervals:
        if t0 <= t <= t1:
            return True
    return False


def _compute_cymbal_reference(
    audio: dict[str, np.ndarray],
    sr: int,
    active_intervals: list[tuple[float, float]],
) -> tuple[bool, float, float, float, float, float]:
    """Derive song-adaptive cymbal peak floors, Mix reference dB, and clean-crash separation flag."""
    hh_p95 = _active_peak_p95(audio["hh"], sr, active_intervals)
    ride_p95 = _active_peak_p95(audio["ride"], sr, active_intervals)
    crash_p95 = _active_peak_p95(audio["crash"], sr, active_intervals)

    cym_mix = audio["hh"] + audio["ride"] + audio["crash"]
    step_100 = max(1, int(0.100 * sr))
    rms_dbs: list[float] = []
    for t0, t1 in active_intervals:
        s0, s1 = max(0, int(t0 * sr)), min(len(cym_mix), int(t1 * sr))
        for k in range(s0, s1 - step_100 + 1, step_100):
            rms = float(np.sqrt(np.mean(cym_mix[k : k + step_100] ** 2)))
            if rms > 1e-6:
                rms_dbs.append(float(20.0 * np.log10(rms)))

    cym_ref_db = float(np.percentile(rms_dbs, 85)) if rms_dbs else -42.0
    # Codec-sensitive (zai-chu-fa 0.53 on mp3, 0.68 on AAC); its main consumer, the crash re-trigger filter,
    # is exempted by stem ADTOF CY so the flip no longer drops real crashes.
    crash_is_clean = bool(crash_p95 >= 0.55 * max(hh_p95, 1e-6) and crash_p95 >= 0.03)
    ride_floor_db = max(-62.0, cym_ref_db - 19.0)
    return crash_is_clean, hh_p95, ride_p95, crash_p95, cym_ref_db, ride_floor_db


def _fuse_kick_hits(
    audio: dict[str, np.ndarray],
    y_kick_f: np.ndarray,
    y_kick_click: np.ndarray,
    y_kick_sub: np.ndarray,
    y_kick_mid: np.ndarray,
    raw_kick: list[tuple[float, float, float]],
    adtof_kicks: Optional[list[tuple[float, float]]],
    snare_times: list[float],
    active_intervals: list[tuple[float, float]],
    ev: _Evidence,
    sr: int,
    ev_mix: Optional[_Evidence] = None,
) -> tuple[list[RawHit], list[float]]:
    """Fuse ADTOF Kick + Kick stem verification, rescue loud misses, and suppress decay ripples."""
    kick_p95 = max(_active_peak_p95(audio["kick"], sr, active_intervals), 0.02)
    cands: list[tuple[float, float, float, float]] = []

    if adtof_kicks is not None:
        adtof_times_raw: list[float] = []
        raw_cands: list[tuple[float, float, float, float, bool]] = []
        min_pk = max(0.012, 0.10 * kick_p95)
        for t, prob in adtof_kicks:
            if not _in_active_intervals(t, active_intervals):
                continue
            t_al = _align_kick_onset(y_kick_click, y_kick_f, sr, t)
            pk = _window_peak(audio["kick"], sr, t_al, 6.0, 32.0)
            rw = _window_rms(audio["kick"], sr, t_al, 5.0, 28.0)
            if pk < min_pk:
                continue
            adtof_times_raw.append(t_al)
            raw_cands.append((t_al, pk, rw, min(0.98, 0.72 + 0.28 * prob), prob >= 0.55))

        adtof_times_sorted = sorted(adtof_times_raw)
        for t, pk, rw in raw_kick:
            if ev.at(t, "BD") < RESCUE_MIN_ACT["BD"]:
                trace.record("stem",t,"kick","weak_activation","rejected")
                continue
            if ev_mix is not None and ev_mix.at(t, "BD") < RESCUE_MIX_MIN_BD:
                trace.record("stem",t,"kick","mix_disagrees","rejected")
                continue
            if pk >= 0.28 * kick_p95 and not _has_concurrent_hit(t, adtof_times_sorted, 0.045):
                k_pre = _window_rms(y_kick_f, sr, t - 0.022, 12.0, 12.0)
                k_att = _window_rms(y_kick_f, sr, t + 0.015, 15.0, 18.0)
                if k_att >= 1.45 * max(k_pre, 1e-4):
                    raw_cands.append((t, pk, rw, 0.88, False))

        kick_med = float(np.median([c[2] for c in raw_cands])) if raw_cands else 0.05
        # Song-relative beater-click baseline from confident non-tom kicks
        base_click_db: Optional[float] = None
        if ev.available:
            clean_clicks = [
                float(20.0 * np.log10(_window_rms(y_kick_click, sr, t_c, 5.0, 25.0) + 1e-9))
                for t_c, _, _, _, _ in raw_cands
                if ev.at(t_c, "BD") >= 0.60 and ev.at(t_c, "TT") < 0.10
            ]
            if len(clean_clicks) >= KICK_TOM_BLEED_MIN_REF_KICKS:
                base_click_db = float(np.median(clean_clicks))

        for t, pk, rw, conf, strong_adtof in raw_cands:
            if base_click_db is not None:
                a_tt = ev.at(t, "TT")
                a_bd = ev.at(t, "BD")
                if a_tt >= KICK_TOM_BLEED_MIN_TT and a_bd < KICK_TOM_BLEED_MAX_BD:
                    tom_rms = _window_rms(audio["toms"], sr, t, 5.0, 35.0)
                    kick_rms = max(_window_rms(audio["kick"], sr, t, 5.0, 35.0), 1e-6)
                    click_db = float(20.0 * np.log10(_window_rms(y_kick_click, sr, t, 5.0, 25.0) + 1e-9))
                    if (
                        tom_rms >= KICK_TOM_BLEED_MIN_TOM_RATIO * kick_rms
                        and click_db <= base_click_db - KICK_TOM_BLEED_CLICK_DROP_DB
                    ):
                        continue
            if _has_concurrent_hit(t, snare_times, 0.022):
                snare_rms_at_t = _window_rms(audio["snare"], sr, t, 5.0, 28.0)
                sub_e = _window_rms(y_kick_sub, sr, t, 5.0, 35.0)
                mid_e = _window_rms(y_kick_mid, sr, t, 5.0, 35.0) + 1e-8
                if strong_adtof:
                    if (sub_e / mid_e) < 0.70 and rw < 0.22 * snare_rms_at_t:
                        continue
                else:
                    if rw < 0.35 * kick_med or rw < 0.28 * snare_rms_at_t or (sub_e / mid_e) < 1.05:
                        continue
            cands.append((t, pk, rw, conf))
    else:
        kick_med = float(np.median([r for _, _, r in raw_kick])) if raw_kick else 0.05
        for t, pk, rw in raw_kick:
            if _has_concurrent_hit(t, snare_times, 0.020):
                snare_rms_at_t = _window_rms(audio["snare"], sr, t, 5.0, 28.0)
                sub_e = _window_rms(y_kick_sub, sr, t, 5.0, 35.0)
                mid_e = _window_rms(y_kick_mid, sr, t, 5.0, 35.0) + 1e-8
                if rw < 0.35 * kick_med or rw < 0.28 * snare_rms_at_t or (sub_e / mid_e) < 1.05:
                    continue
            cands.append((t, pk, rw, 0.92))

    clean = _suppress_decay_echoes(cands, y_kick_f, sr, "kick")
    kick_p90 = float(np.percentile([p for _, p, _, _ in clean], 90)) if clean else kick_p95
    hits = [
        RawHit("kick", "BD", t, pk, rw, _scale_velocity(pk, kick_p90, 75, 124), confidence=round(conf, 3))
        for t, pk, rw, conf in clean
    ]
    return hits, [h.time_sec for h in hits]


def _fuse_snare_hits(
    audio: dict[str, np.ndarray],
    y_snare_f: np.ndarray,
    raw_snare: list[tuple[float, float, float]],
    adtof_snares: Optional[list[tuple[float, float]]],
    active_intervals: list[tuple[float, float]],
    ev: _Evidence,
    sr: int,
) -> tuple[list[RawHit], list[float], list[tuple[float, float, float]]]:
    """Fuse ADTOF Snare + Snare stem verification, classify SR/SD/SG, and suppress ripples.

    Snare-stem hits that ADTOF hears as toms are returned separately as (t, pk, rw) tom candidates.
    """
    snare_p95 = max(_active_peak_p95(audio["snare"], sr, active_intervals), 0.02)
    cands: list[tuple[float, float, float, float]] = []

    if adtof_snares is not None:
        adtof_times: list[float] = []
        min_pk = max(0.008, 0.06 * snare_p95)
        for t, prob in adtof_snares:
            if not _in_active_intervals(t, active_intervals):
                continue
            t_al = _align_to_stem_attack(y_snare_f, sr, t, pre_ms=6.0, post_ms=24.0)
            pk = _window_peak(audio["snare"], sr, t_al, 6.0, 28.0)
            rw = _window_rms(audio["snare"], sr, t_al, 5.0, 28.0)
            if pk < min_pk:
                continue
            adtof_times.append(t_al)
            cands.append((t_al, pk, rw, min(0.98, 0.74 + 0.24 * prob)))

        adtof_times_sorted = sorted(adtof_times)
        for t, pk, rw in raw_snare:
            if pk >= 0.26 * snare_p95 and not _has_concurrent_hit(t, adtof_times_sorted, 0.045):
                s_pre = _window_rms(y_snare_f, sr, t - 0.022, 12.0, 12.0)
                s_att = _window_rms(y_snare_f, sr, t + 0.015, 15.0, 18.0)
                if s_att >= 1.50 * max(s_pre, 1e-4):
                    cands.append((t, pk, rw, 0.88))
    else:
        for t, pk, rw in raw_snare:
            cands.append((t, pk, rw, 0.92))

    clean = _suppress_decay_echoes(cands, y_snare_f, sr, "snare")
    tom_like: list[tuple[float, float, float]] = []
    if ev.available:
        # Toms also buzz the snare wires, so wire noise only overrules ADTOF in the ambiguous SD range.
        y_wire = _bandpass(audio["snare"], sr, 1500.0, 10000.0)
        y_body = _bandpass(audio["snare"], sr, 100.0, 600.0)

        def _wire_db(ts: float) -> float:
            return float(
                20.0 * np.log10(
                    max(_window_rms(y_wire, sr, ts, 0.0, 60.0), 1e-9) / max(_window_rms(y_body, sr, ts, 0.0, 60.0), 1e-9)
                )
            )

        confident = [_wire_db(t) for t, _, _, _ in clean if ev.at(t, "SD") >= 0.6]
        wire_ref = float(np.median(confident)) if len(confident) >= 8 else None
        for t, pk, rw, _ in clean:
            if not ev.tom_rerouted(t):
                continue
            if ev.at(t, "SD") < TOM_REROUTE_CLEAR_SD or (
                wire_ref is not None and _wire_db(t) < wire_ref - TOM_REROUTE_WIRE_MARGIN_DB
            ):
                tom_like.append((t, pk, rw))
    if tom_like:
        rerouted = {t for t, _, _ in tom_like}
        clean = [c for c in clean if c[0] not in rerouted]
    snare_peaks = [p for _, p, _, _ in clean]
    snare_med = float(np.median(snare_peaks)) if snare_peaks else 0.05
    snare_p90 = float(np.percentile(snare_peaks, 90)) if snare_peaks else snare_p95

    hits: list[RawHit] = []
    for t, pk, rw, base_conf in clean:
        i0 = max(0, int(t * sr))
        i1 = min(len(audio["snare"]), int((t + 0.045) * sr))
        seg = audio["snare"][i0:i1]
        centroid = 2000.0
        if len(seg) >= 256:
            mag = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
            freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
            mask = freqs >= 150.0
            centroid = float(np.sum(freqs[mask] * mag[mask]) / (np.sum(mag[mask]) + 1e-8))

        if (pk > 1.40 * snare_med and centroid > 2700.0) or pk > 1.68 * snare_med:
            voice: VoiceCode = "SR"
            conf = max(0.90, base_conf)
        elif pk < 0.42 * snare_med:
            # A quiet stem onset that ADTOF does not hear as a snare is bleed, not a ghost note.
            if ev.at(t, "SD") < RESCUE_MIN_ACT["SG"]:
                continue
            voice = "SG"
            conf = 0.78
        else:
            voice = "SD"
            conf = max(0.92, base_conf)

        vel = _scale_velocity(pk, snare_p90, 38 if voice == "SG" else 74, 127)
        hits.append(RawHit("snare", voice, t, pk, rw, vel, confidence=round(conf, 3)))

    return hits, [h.time_sec for h in hits], tom_like


def _fuse_tom_hits(
    audio: dict[str, np.ndarray],
    y_toms_f: np.ndarray,
    y_snare_f: np.ndarray,
    raw_toms: list[tuple[float, float, float]],
    adtof_toms: Optional[list[tuple[float, float]]],
    kick_times: list[float],
    snare_times: list[float],
    active_intervals: list[tuple[float, float]],
    snare_tom_like: list[tuple[float, float, float]],
    ev: _Evidence,
    sr: int,
) -> list[RawHit]:
    """Fuse ADTOF Toms with Tom stem verification, bleed gates, echo pruning, and F0 clustering.

    ``snare_tom_like`` are toms that separation routed into the snare stem (ADTOF hears TT, not SD).
    """
    raw_tom_p95 = float(np.percentile([p for _, p, _ in raw_toms], 95)) if raw_toms else 0.0
    tom_p95 = max(_active_peak_p95(audio["toms"], sr, active_intervals), raw_tom_p95, 0.05)
    tom_floor = max(0.035, 0.16 * tom_p95)
    y_toms_hi = _bandpass(audio["toms"], sr, 110.0, 450.0)
    y_toms_stick = _bandpass(audio["toms"], sr, 450.0, 4000.0)
    y_kick_hi = _bandpass(audio["kick"], sr, 110.0, 450.0)

    def _validate_tom(
        t: float,
        min_att_ratio: float,
        adtof_prob: Optional[float] = None,
        in_roll: bool = False,
        prev_roll_t: Optional[float] = None,
    ) -> Optional[tuple[float, float]]:
        pk = _window_peak(audio["toms"], sr, t, 5.0, 25.0)
        if pk < tom_floor:
            return None
        # Skip fixed pre-window attack step for confirmed ADTOF rolls; use valley RMS for rapid raw tom fills
        if prev_roll_t is not None:
            rms_pre = _valley_rms(y_toms_f, sr, prev_roll_t, t, prev_guard_ms=16.0)
            rms_att = _window_rms(y_toms_f, sr, t + 0.012, 12.0, 18.0)
            if rms_att < min_att_ratio * max(rms_pre, 1e-4):
                return None
        elif not (adtof_prob is not None and (in_roll or (adtof_prob >= 0.62 and pk >= 1.5 * tom_floor))):
            rms_pre = _window_rms(y_toms_f, sr, t - 0.022, 14.0, 14.0)
            rms_att = _window_rms(y_toms_f, sr, t + 0.012, 12.0, 18.0)
            if rms_att < min_att_ratio * max(rms_pre, 1e-4):
                return None
        rw = _window_rms(audio["toms"], sr, t, 5.0, 28.0)
        has_k = _has_concurrent_hit(t, kick_times, 0.022)
        has_s = _has_concurrent_hit(t, snare_times, 0.022)
        if has_s:
            s_rms = _window_rms(audio["snare"], sr, t, 5.0, 28.0)
            if rw < (0.35 if (adtof_prob is not None and adtof_prob >= 0.55) else 0.45) * s_rms:
                trace.record("stem", t, "toms", "snare_bleed", "rejected",rms=rw,snare=s_rms)
                return None
        elif has_k:
            k_rms = _window_rms(audio["kick"], sr, t, 5.0, 28.0)
            if adtof_prob is not None and adtof_prob >= 0.52:
                rw_hi = _window_rms(y_toms_hi, sr, t, 5.0, 28.0)
                k_hi = _window_rms(y_kick_hi, sr, t, 5.0, 28.0)
                if rw < 0.18 * k_rms or (rw_hi < 0.25 * k_hi and pk < 0.28 * tom_p95):
                    return None
            elif rw < 0.45 * k_rms:
                return None
        return pk, rw

    cands: list[tuple[float, float, float, float]] = []
    adtof_times: list[float] = []
    if adtof_toms is not None:
        active_adtof_toms = [
            (t, prob) for t, prob in adtof_toms if _in_active_intervals(t, active_intervals)
        ]
        for idx_t, (t, prob) in enumerate(active_adtof_toms):
            t_al = _align_to_stem_attack(y_toms_f, sr, t, pre_ms=8.0, post_ms=26.0)
            prev_near = idx_t > 0 and (t - active_adtof_toms[idx_t - 1][0]) <= 0.19
            next_near = idx_t + 1 < len(active_adtof_toms) and (active_adtof_toms[idx_t + 1][0] - t) <= 0.19
            in_roll = (prev_near or next_near) and prob >= 0.50
            res = _validate_tom(
                t_al,
                min_att_ratio=1.25 if prob >= 0.55 else 1.35,
                adtof_prob=prob,
                in_roll=in_roll,
            )
            if res is None:
                # Empty toms stem but a confident non-snare tom: separation put it in the snare stem.
                if (
                    prob >= 0.5
                    and ev.at(t, "SD") < TOM_REROUTE_CLEAR_SD
                    and not _has_concurrent_hit(t, snare_times, 0.03)
                ):
                    t_sn = _align_to_stem_attack(y_snare_f, sr, t, pre_ms=8.0, post_ms=26.0)
                    pk_sn = _window_peak(audio["snare"], sr, t_sn, 5.0, 25.0)
                    if pk_sn >= tom_floor:
                        snare_tom_like = snare_tom_like + [(t_sn, pk_sn, _window_rms(audio["snare"], sr, t_sn, 5.0, 28.0))]
                continue
            pk, rw = res
            adtof_times.append(t_al)
            cands.append((t_al, pk, rw, min(0.95, 0.65 + 0.30 * prob)))

    adtof_times_sorted = sorted(adtof_times)
    for t, pk, rw in raw_toms:
        dedup_tol = 0.036 if pk >= 1.5 * tom_floor else 0.055
        if adtof_toms is not None and _has_concurrent_hit(t, adtof_times_sorted, dedup_tol):
            continue
        if ev.at(t, "TT") < RESCUE_MIN_ACT["TT"]:
            continue
        near_prev = [pt for pt in adtof_times_sorted if 0.0 < (t - pt) <= 0.12]
        if near_prev:
            val_hi = _valley_rms(y_toms_stick, sr, near_prev[-1], t, prev_guard_ms=14.0)
            att_hi = _window_rms(y_toms_stick, sr, t + 0.010, 10.0, 14.0)
            hi_pk = _window_peak(y_toms_stick, sr, t, 4.0, 20.0)
            if att_hi < 1.65 * max(val_hi, 1e-4) or hi_pk < 0.008:
                continue
        res = _validate_tom(
            t,
            min_att_ratio=1.35 if (near_prev and pk >= 1.5 * tom_floor) else 1.55,
            prev_roll_t=near_prev[-1] if near_prev else None,
        )
        if res is not None:
            cands.append((t, res[0], res[1], 0.85))

    clean = _suppress_decay_echoes(cands, y_toms_f, sr, "toms")
    from_snare_stem: set[float] = set()
    if snare_tom_like:
        clean_times = sorted(c[0] for c in clean)
        for t, pk, rw in sorted(snare_tom_like):
            if not _has_concurrent_hit(t, clean_times, 0.038):
                clean.append((t, pk, rw, 0.82))
                bisect.insort(clean_times, t)
                from_snare_stem.add(t)
        clean.sort(key=lambda c: c[0])
    y_toms_snare = audio["toms"] + audio["snare"] if from_snare_stem else audio["toms"]

    surviving_toms: list[RawHit] = []
    for t, pk, rw, base_conf in clean:
        f0_hz, f0_conf = _estimate_tom_f0(y_toms_snare if t in from_snare_stem else audio["toms"], sr, t)
        vel = _scale_velocity(pk, tom_p95, 72, 122)
        conf = round(0.5 * base_conf + 0.5 * (0.55 + 0.40 * f0_conf), 3)
        surviving_toms.append(RawHit("toms", "T2", t, pk, rw, vel, confidence=conf, f0_hz=f0_hz))

    _assign_tom_voices(surviving_toms)
    return surviving_toms


def _detect_offbeat_cymbal_bars(
    audio: dict[str, np.ndarray],
    bar_frames: list[dict],
    hh_p95_active: float,
    sr: int,
) -> dict[int, bool]:
    """Identify bars driven by offbeat 8th-note cymbals (& counts) rather than on-beat 2/3/4."""
    y_hc = audio["hh"] + audio["crash"]
    bar_is_offbeat: dict[int, bool] = {}
    off_floor = max(0.018, 0.22 * hh_p95_active)
    for bi, bf in enumerate(bar_frames):
        if bf["is_tacet"]:
            continue
        bts = bf.get("beat_times") or []
        if len(bts) < 2:
            bar_is_offbeat[bi] = False
            continue
        on234 = [_window_peak(y_hc, sr, bts[k], 8.0, 32.0) for k in range(1, len(bts))]
        off_pts = [
            _window_peak(
                y_hc,
                sr,
                bts[k] + 0.5 * ((bts[k + 1] if k + 1 < len(bts) else bf["end_sec"]) - bts[k]),
                8.0,
                32.0,
            )
            for k in range(len(bts))
        ]
        on_med = float(np.median(on234)) if on234 else 1e-5
        off_med = float(np.median(off_pts)) if off_pts else 0.0
        bar_is_offbeat[bi] = bool(off_med >= 1.55 * max(on_med, 1e-5) and off_med >= off_floor)
    return bar_is_offbeat


def _fuse_cymbal_hits(
    audio: dict[str, np.ndarray],
    y_hh_f: np.ndarray,
    y_ride_f: np.ndarray,
    y_cym_f: np.ndarray,
    raw_hh: list[tuple[float, float, float]],
    raw_ride: list[tuple[float, float, float]],
    raw_crash: list[tuple[float, float, float]],
    adtof_hits: Optional[dict[str, list[tuple[float, float]]]],
    kick_times: list[float],
    snare_times: list[float],
    bar_frames: list[dict],
    bar_is_offbeat: dict[int, bool],
    rc_intervals: list[tuple[float, float]],
    active_intervals: list[tuple[float, float]],
    crash_is_clean: bool,
    hh_p95_active: float,
    ride_p95_active: float,
    crash_p95_active: float,
    cym_ref_db: float,
    ride_floor_db: float,
    ev: _Evidence,
    sr: int,
    clean_drums: bool = False,
) -> list[RawHit]:
    """Fuse ADTOF HH/Cymbals with DrumSep stems for CR/CR2, RD/RB, and HH/HO/HF."""
    promote_min_cy = CRASH_PROMOTE_MIN_CY_CLEAN if clean_drums else CRASH_PROMOTE_MIN_CY
    relative_min_cy = CRASH_RELATIVE_MIN_CY_CLEAN if clean_drums else CRASH_RELATIVE_MIN_CY
    out: list[RawHit] = []
    y_hc = audio["hh"] + audio["crash"]
    song_has_ride = bool(ride_p95_active >= 0.14 * max(hh_p95_active, 1e-6))

    active_bar_indices = [bi for bi, bf in enumerate(bar_frames) if not bf["is_tacet"]]
    last_active_bar_idx = active_bar_indices[-1] if active_bar_indices else -1
    bar_hc_dbs: dict[int, float] = {}
    bar_ride_dbs: dict[int, float] = {}
    bar_ride_hh_ratios: dict[int, float] = {}
    for bi in active_bar_indices:
        bf = bar_frames[bi]
        s0 = max(0, int(bf["start_sec"] * sr))
        s1 = min(len(y_hc), int(bf["end_sec"] * sr))
        seg = y_hc[s0:s1]
        bar_hc_dbs[bi] = float(20.0 * np.log10(float(np.sqrt(np.mean(seg ** 2))) + 1e-9)) if len(seg) else -80.0
        seg_rd = audio["ride"][s0:s1]
        seg_hh = audio["hh"][s0:s1]
        rd_rms_b = float(np.sqrt(np.mean(seg_rd ** 2))) if len(seg_rd) else 0.0
        hh_rms_b = float(np.sqrt(np.mean(seg_hh ** 2))) if len(seg_hh) else 0.0
        bar_ride_dbs[bi] = float(20.0 * np.log10(rd_rms_b + 1e-9))
        bar_ride_hh_ratios[bi] = rd_rms_b / max(hh_rms_b, 1e-9)

    p82_hc_db = float(np.percentile(list(bar_hc_dbs.values()), 82)) if len(bar_hc_dbs) >= 8 else 0.0
    # Song-relative baseline for hi-hat -> ride stem bleed (guards against codec/kit bleed shifting ride/hh up).
    # Capped at 0.35 so genuinely ride-heavy songs (median bar rd/hh >> 0.35) are not over-gated.
    song_ride_bleed_base = (
        min(float(np.median(list(bar_ride_hh_ratios.values()))), 0.35)
        if bar_ride_hh_ratios
        else 0.0
    )
    ride_bar_ratio_thr = max(0.32, 2.5 * song_ride_bleed_base)
    ride_hit_ratio_thr = max(0.30, 2.0 * song_ride_bleed_base)
    ride_dom_ratio_thr = max(1.60, 6.0 * song_ride_bleed_base)

    def _in_rc_interval(ts: float) -> bool:
        return any((a - 0.02) <= ts <= (b_end + 0.02) for a, b_end in rc_intervals)

    def _find_bar_idx(ts: float) -> int:
        for bi, bf in enumerate(bar_frames):
            if bf["start_sec"] - 0.04 <= ts < bf["end_sec"] - 0.04:
                return bi
        return last_active_bar_idx

    crash_p90 = max(crash_p95_active, 0.04)
    hh_p90 = max(hh_p95_active, 0.04)
    ride_p90 = max(ride_p95_active, 0.04)
    hh_med = float(np.median([p for _, p, _ in raw_hh])) if raw_hh else max(0.02, 0.45 * hh_p90)

    if adtof_hits is None:
        # Strengthened pure-stem DSP fallback
        crash_times = [t for t, _, _ in raw_crash]
        for t, pk, rw in raw_crash:
            out.append(RawHit("crash", "CR", t, pk, rw, _scale_velocity(pk, crash_p90, 86, 126), confidence=0.92))

        hh_times = [t for t, _, _ in raw_hh]
        hh_cands: list[tuple[int, float, float, float, float, float, float, int]] = []
        sustains_by_bar: dict[int, list[float]] = {}
        for i, (t, pk, rw) in enumerate(raw_hh):
            if _in_rc_interval(t):
                continue
            if _has_concurrent_hit(t, crash_times, 0.024):
                cr_rms = _window_rms(audio["crash"], sr, t, 5.0, 30.0)
                if rw < 0.72 * cr_rms:
                    continue
            next_t = hh_times[i + 1] if i + 1 < len(hh_times) else (t + 0.45)
            sustain, lo_hi = _compute_cymbal_sustain_and_body(y_hc, sr, t, next_t)
            pk_cr = _window_peak(audio["crash"], sr, t, 5.0, 60.0)
            bi = _find_bar_idx(t)
            hh_cands.append((i, t, pk, rw, sustain, lo_hi, pk_cr, bi))
            sustains_by_bar.setdefault(bi, []).append(sustain)

        bar_med_sustain = {bi: float(np.median(v)) if v else 0.0 for bi, v in sustains_by_bar.items()}
        for i, t, pk, rw, sustain, lo_hi, pk_cr, bi in hh_cands:
            bf = bar_frames[bi] if 0 <= bi < len(bar_frames) else None
            is_finale_b1 = bi == last_active_bar_idx and bf is not None and abs(t - bf["start_sec"]) < 0.12
            has_snare_near = _has_concurrent_hit(t, snare_times, 0.025)
            if crash_is_clean:
                cr_pre = _window_rms(audio["crash"], sr, t - 0.022, 12.0, 12.0)
                cr_att = _window_rms(audio["crash"], sr, t + 0.015, 15.0, 20.0)
                hh_att = _window_rms(audio["hh"], sr, t + 0.015, 15.0, 20.0)
                is_crash = (
                    cr_att >= 1.45 * max(cr_pre, 1e-4)
                    and cr_att >= 0.70 * max(hh_att, 1e-4)
                    and pk_cr >= max(0.012, 0.22 * crash_p95_active)
                ) or (is_finale_b1 and pk_cr >= 0.15 * crash_p95_active and sustain >= 0.78)
            else:
                is_wash_bar = (
                    len(bar_hc_dbs) >= 8
                    and bar_hc_dbs.get(bi, -90.0) >= p82_hc_db
                    and bar_med_sustain.get(bi, 0.0) >= 0.85
                )
                is_crash = (
                    (not has_snare_near and sustain >= 0.80 and lo_hi >= 0.075)
                    or (pk_cr >= max(0.0025, 0.12 * max(crash_p95_active, 0.01)) and sustain >= 0.78)
                    or (is_wash_bar and sustain >= 0.82)
                    or (is_finale_b1 and sustain >= 0.75)
                )
            if is_crash and not _has_concurrent_hit(t, crash_times, 0.05):
                vel = _scale_velocity(pk, hh_p90, 92, 126)
                out.append(RawHit("crash", "CR", t, pk, rw, vel, confidence=0.90))
                if is_finale_b1 and pk >= 0.65 * hh_p90:
                    out.append(RawHit("crash", "CR2", t, pk, rw, vel, confidence=0.88))
            else:
                voice = _classify_hihat(audio["hh"], sr, hh_times, i, hh_med, sustain=sustain)
                out.append(RawHit("hh", voice, t, pk, rw, _scale_velocity(pk, hh_p90, 48 if voice == "HF" else 65, 114), confidence=0.86))

        for t, pk, rw in raw_ride:
            if _in_rc_interval(t):
                continue
            cr_rms = _window_rms(audio["crash"], sr, t, 5.0, 30.0)
            hh_rms = _window_rms(audio["hh"], sr, t, 5.0, 28.0)
            if rw < 0.60 * max(hh_rms, cr_rms):
                continue
            out.append(RawHit("ride", _classify_ride(audio["ride"], sr, t), t, pk, rw, _scale_velocity(pk, ride_p90, 68, 118), confidence=0.84))
        return out

    # Hybrid path: ADTOF Cymbals + ADTOF HH routed via DrumSep 6 stems
    ad_cy_raw = [
        (_align_to_stem_attack(y_cym_f, sr, t, pre_ms=4.0, post_ms=26.0), prob)
        for t, prob in adtof_hits.get("cymbals", [])
        if _in_active_intervals(t, active_intervals) and not _in_rc_interval(t)
    ]
    ad_hh_raw = [
        (_align_to_stem_attack(y_cym_f, sr, t, pre_ms=4.0, post_ms=26.0), prob)
        for t, prob in adtof_hits.get("hh", [])
        if _in_active_intervals(t, active_intervals) and not _in_rc_interval(t)
    ]

    hat_cents = [c for c in (_spectral_centroid(audio["ride"], sr, t) for t, p in ad_hh_raw if p >= RIDE_VETO_MIN_HH) if c > 0.0]
    hat_ride_centroid = float(np.median(hat_cents)) if len(hat_cents) >= RIDE_VETO_MIN_REF_HATS else 0.0

    def _hat_in_ride_stem(ts: float) -> bool:
        return (
            hat_ride_centroid > 0.0
            and ev.at(ts, "HH") >= RIDE_VETO_MIN_HH
            and _spectral_centroid(audio["ride"], sr, ts) < RIDE_VETO_CENTROID_RATIO * hat_ride_centroid
        )

    emitted_crash_times: list[float] = []
    emitted_ride_times: list[float] = []
    rerouted_hh_times: list[tuple[float, float]] = []

    # A. Gather raw ADTOF crash candidates + rescue clear Beat-1 crashes from raw_crash,
    #    then filter ringing-tail re-triggers in chronological order.
    ad_cym_times_sorted = sorted(t for t, _ in ad_cy_raw)
    ad_hh_times_sorted = sorted(t for t, _ in ad_hh_raw)
    crash_cands: list[tuple[float, float, float, int, float, bool]] = []
    seen_cy_times: list[float] = []

    for idx_c, (t, prob) in enumerate(ad_cy_raw):
        cr_rms = _window_rms(audio["crash"], sr, t, 5.0, 30.0)
        rd_rms = _window_rms(audio["ride"], sr, t, 5.0, 30.0)
        hh_rms = _window_rms(audio["hh"], sr, t, 5.0, 30.0)
        cr_db = float(20.0 * np.log10(cr_rms + 1e-9))
        rd_db = float(20.0 * np.log10(rd_rms + 1e-9))

        bi = _find_bar_idx(t)
        bf = bar_frames[bi] if 0 <= bi < len(bar_frames) else None
        is_finale_b1 = bi == last_active_bar_idx and bf is not None and abs(t - bf["start_sec"]) < 0.12

        if (
            song_has_ride
            and rd_db >= ride_floor_db
            and rd_rms >= 0.65 * max(cr_rms, hh_rms)
            and rd_rms > 0.55 * cr_rms
        ):
            rd_pre = _window_rms(y_ride_f, sr, t - 0.022, 12.0, 12.0)
            rd_att = _window_rms(y_ride_f, sr, t + 0.015, 15.0, 18.0)
            if rd_att >= 1.45 * max(rd_pre, 1e-5):
                pk = _window_peak(audio["ride"], sr, t, 5.0, 35.0)
                vel = _scale_velocity(pk, ride_p90, 72, 120)
                out.append(RawHit("ride", _classify_ride(audio["ride"], sr, t), t, pk, rd_rms, vel, confidence=round(0.75 + 0.22 * prob, 3)))
                emitted_ride_times.append(t)
            continue

        next_t = ad_cy_raw[idx_c + 1][0] if idx_c + 1 < len(ad_cy_raw) else (t + 0.55)
        sustain, _ = _compute_cymbal_sustain_and_body(y_hc, sr, t, next_t)
        cym_pk = _window_peak(y_hc + audio["ride"], sr, t, 5.0, 45.0)
        cr_pk = _window_peak(audio["crash"], sr, t, 5.0, 45.0)
        pk_use = cr_pk if crash_is_clean else cym_pk

        if cr_db >= max(-60.0, cym_ref_db - 20.0) or (not crash_is_clean and cym_pk >= 0.012 and (sustain >= 0.72 or prob >= 0.35)):
            crash_cands.append((t, pk_use, max(cr_rms, hh_rms), bi, round(0.78 + 0.20 * prob, 3), is_finale_b1))
            seen_cy_times.append(t)
        elif crash_is_clean and hh_rms > 1.75 * max(cr_rms, rd_rms):
            if not _has_concurrent_hit(t, ad_hh_times_sorted, 0.035):
                rerouted_hh_times.append((t, prob))

    # B. Merge Beat-1/accented Crash hits from raw_crash missed by ADTOF cymbals
    seen_cy_sorted = sorted(seen_cy_times)
    cy_and_hh_sorted = sorted(ad_hh_times_sorted + seen_cy_sorted)
    cr_dedup_tol = 0.055 if crash_is_clean else 0.12
    for t, pk, rw in raw_crash:
        if _in_rc_interval(t) or _has_concurrent_hit(t, seen_cy_sorted, cr_dedup_tol):
            continue
        if ev.at(t, "CY") < RESCUE_MIN_ACT["CYM"]:
            continue
        near_prev_cy = [pt for pt in cy_and_hh_sorted if 0.0 < (t - pt) < 0.175]
        if near_prev_cy:
            cym_val = _valley_rms(y_cym_f, sr, near_prev_cy[-1], t, prev_guard_ms=16.0)
            cym_att = _window_rms(y_cym_f, sr, t + 0.014, 14.0, 14.0)
            if cym_att < 1.70 * max(cym_val, 1e-4):
                continue
        cr_pre = _window_rms(audio["crash"], sr, t - 0.024, 12.0, 12.0)
        cr_att = _window_rms(audio["crash"], sr, t + 0.015, 15.0, 20.0)
        hh_rms = _window_rms(audio["hh"], sr, t, 5.0, 30.0)
        if pk >= max(0.014, 0.38 * crash_p95_active) and cr_att >= 1.55 * max(cr_pre, 1e-4) and rw >= 0.55 * hh_rms:
            bi = _find_bar_idx(t)
            bf = bar_frames[bi] if 0 <= bi < len(bar_frames) else None
            is_finale_b1 = bi == last_active_bar_idx and bf is not None and abs(t - bf["start_sec"]) < 0.12
            crash_cands.append((t, pk, rw, bi, 0.88, is_finale_b1))

    ref_cr = crash_p90 if crash_is_clean else hh_p90
    for t, pk_use, rw_use, bi, conf, is_finale_b1 in sorted(crash_cands, key=lambda c: c[0]):
        if emitted_crash_times and (t - emitted_crash_times[-1]) < 0.055:
            continue
        # 8th-note crash rows ring continuously; ADTOF CY (codec-stable: 0.74 mp3 / 0.76 AAC there) marks a new strike.
        if (
            crash_is_clean
            and emitted_crash_times
            and (t - emitted_crash_times[-1]) < CLEAN_CRASH_RING_SEC
            and ev.at(t, "CY") < CLEAN_CRASH_RESTRIKE_MIN_CY
        ):
            cr_pre_win = _window_rms(audio["crash"], sr, t - 0.015, 10.0, 10.0)
            cr_att_win = max(
                _window_rms(audio["crash"], sr, t + 0.016, 16.0, 16.0),
                _window_rms(audio["crash"], sr, t + 0.075, 45.0, 45.0),
            )
            if cr_att_win < 1.12 * max(cr_pre_win, 1e-4):
                continue
        vel = _scale_velocity(pk_use, ref_cr, 88, 126)
        out.append(RawHit("crash", "CR", t, pk_use, rw_use, vel, confidence=conf))
        emitted_crash_times.append(t)
        if is_finale_b1 and pk_use >= 0.60 * ref_cr:
            out.append(RawHit("crash", "CR2", t, pk_use, rw_use, vel, confidence=0.88))

    emitted_crash_sorted = sorted(emitted_crash_times)

    # C. Process ADTOF Hi-Hat (+ any HO reroutes & crisp raw_hh rescues)
    emitted_ride_sorted = sorted(emitted_ride_times)
    bar_hh_peaks: dict[int, list[float]] = {}
    y_cym_all = y_hc + audio["ride"]
    for t, _ in ad_hh_raw + rerouted_hh_times:
        bi_h = _find_bar_idx(t)
        bar_hh_peaks.setdefault(bi_h, []).append(_window_peak(y_cym_all, sr, t, 5.0, 35.0))
    bar_hh_top = {bi_h: float(np.percentile(vals, 80)) for bi_h, vals in bar_hh_peaks.items() if vals}

    all_anchor_cyms = sorted(ad_hh_times_sorted + emitted_crash_sorted + emitted_ride_sorted)
    rescued_hh: list[tuple[float, float]] = []
    for t, pk, _rw in raw_hh:
        if (
            not _in_active_intervals(t, active_intervals)
            or _in_rc_interval(t)
            or _has_concurrent_hit(t, ad_hh_times_sorted, 0.050)
            or _has_concurrent_hit(t, emitted_crash_sorted, 0.050)
            or _has_concurrent_hit(t, emitted_ride_sorted, 0.050)
            or ev.cym(t) < RESCUE_MIN_ACT["CYM"]
        ):
            continue
        bi_r = _find_bar_idx(t)
        b_top = bar_hh_top.get(bi_r, 0.0)
        if pk < max(0.015, 0.30 * hh_p95_active) or (b_top > 0.02 and pk < 0.42 * b_top):
            continue
        cym_att = _window_rms(y_cym_f, sr, t + 0.014, 14.0, 16.0)
        hh_att = _window_rms(y_hh_f, sr, t + 0.014, 14.0, 16.0)
        prev_cr = [ct for ct in emitted_crash_sorted if 0.0 < (t - ct) < 0.145]
        prev_anc = [pt for pt in all_anchor_cyms if 0.0 < (t - pt) < 0.130]
        if prev_cr:
            cym_val = _valley_rms(y_cym_f, sr, prev_cr[-1], t, prev_guard_ms=18.0)
            hh_val = _valley_rms(y_hh_f, sr, prev_cr[-1], t, prev_guard_ms=18.0)
            if cym_att < 2.0 * max(cym_val, 1e-4) or hh_att < 2.0 * max(hh_val, 1e-4):
                continue
        elif prev_anc:
            cym_val = _valley_rms(y_cym_f, sr, prev_anc[-1], t, prev_guard_ms=18.0)
            hh_val = _valley_rms(y_hh_f, sr, prev_anc[-1], t, prev_guard_ms=18.0)
            if cym_att < 1.95 * max(cym_val, 1e-4) or hh_att < 1.85 * max(hh_val, 1e-4):
                continue
        else:
            cym_pre = _window_rms(y_cym_f, sr, t - 0.020, 10.0, 10.0)
            hh_pre = _window_rms(y_hh_f, sr, t - 0.020, 10.0, 10.0)
            if cym_att < 1.48 * max(cym_pre, 1e-4) or hh_att < 1.50 * max(hh_pre, 1e-4):
                continue
        rescued_hh.append((t, 0.55))

    combined_hh = sorted(ad_hh_raw + rerouted_hh_times + rescued_hh, key=lambda item: item[0])
    min_cym_pk = max(0.004, 0.07 * max(hh_p95_active, ride_p95_active, 0.02))
    valid_hh: list[tuple[float, float, float, float]] = []
    for t, prob in combined_hh:
        if _has_concurrent_hit(t, emitted_crash_sorted, 0.038):
            continue
        cym_pk = _window_peak(y_cym_all, sr, t, 5.0, 35.0)
        if cym_pk < min_cym_pk:
            continue
        bi_v = _find_bar_idx(t)
        bf_v = bar_frames[bi_v] if 0 <= bi_v < len(bar_frames) else None
        b_top = bar_hh_top.get(bi_v, 0.0)
        if b_top >= max(0.025, 0.30 * hh_p95_active):
            has_k = _has_concurrent_hit(t, kick_times, 0.028)
            has_s = _has_concurrent_hit(t, snare_times, 0.028)
            if bar_is_offbeat.get(bi_v, False):
                if (has_k or has_s) and cym_pk < 0.34 * b_top:
                    k_pk = _window_peak(audio["kick"], sr, t, 5.0, 30.0) if has_k else 0.0
                    s_pk = _window_peak(audio["snare"], sr, t, 5.0, 30.0) if has_s else 0.0
                    if cym_pk < 0.22 * max(k_pk, s_pk):
                        continue
                elif cym_pk < 0.38 * b_top:
                    continue
            else:
                is_near_quarter = bf_v is not None and any(
                    abs(t - bt) <= 0.038 for bt in (bf_v.get("beat_times") or [])
                )
                if not (is_near_quarter and prob >= 0.30) and (has_k or has_s) and cym_pk < 0.24 * b_top:
                    k_pk = _window_peak(audio["kick"], sr, t, 5.0, 30.0) if has_k else 0.0
                    s_pk = _window_peak(audio["snare"], sr, t, 5.0, 30.0) if has_s else 0.0
                    if cym_pk < 0.14 * max(k_pk, s_pk):
                        continue
        valid_hh.append((t, cym_pk, _window_rms(audio["hh"], sr, t, 5.0, 28.0), prob))

    # Prune Open-HH & Crash decay ripples on odd 16ths / ringing tails before sustain & Open/Closed classification
    pruned_hh: list[tuple[float, float, float, float]] = []
    for t, cym_pk, hh_rw, prob in valid_hh:
        prev_crs = [ct for ct in emitted_crash_sorted if 0.0 < (t - ct) < 0.135]
        if prev_crs and prob <= 0.60:
            cym_val = _valley_rms(y_cym_f, sr, prev_crs[-1], t, prev_guard_ms=18.0)
            cym_att = _window_rms(y_cym_f, sr, t + 0.014, 14.0, 14.0)
            if cym_att < 1.85 * max(cym_val, 1e-5):
                continue
        if pruned_hh:
            prev_t = pruned_hh[-1][0]
            dt_ms = (t - prev_t) * 1000.0
            if dt_ms < 240.0:
                cur_f_rw = _window_rms(y_hh_f, sr, t, 5.0, 28.0)
                prev_f_rw = _window_rms(y_hh_f, sr, prev_t, 5.0, 28.0)
                val = _valley_rms(y_hh_f, sr, prev_t, t, prev_guard_ms=20.0)
                att = _window_rms(y_hh_f, sr, t + 0.014, 14.0, 14.0)
                if (
                    dt_ms < 135.0
                    and val >= 0.18 * prev_f_rw
                    and att < 1.85 * max(val, 1e-5)
                    and cur_f_rw <= 1.18 * max(prev_f_rw, 1e-5)
                ) or (
                    bar_is_offbeat.get(_find_bar_idx(t), False)
                    and att < 0.85 * max(val, 1e-5)
                    and cur_f_rw < 0.45 * max(prev_f_rw, 1e-5)
                ):
                    continue
        pruned_hh.append((t, cym_pk, hh_rw, prob))
    valid_hh = pruned_hh

    valid_hh_times = [item[0] for item in valid_hh]
    hh_cands: list[tuple[int, float, float, float, float, float, float, int, float]] = []
    sustains_by_bar: dict[int, list[float]] = {}
    for i, (t, pk, rw, prob) in enumerate(valid_hh):
        next_t = valid_hh_times[i + 1] if i + 1 < len(valid_hh_times) else (t + 0.45)
        sustain, lo_hi = _compute_cymbal_sustain_and_body(y_hc, sr, t, next_t)
        pk_cr = _window_peak(audio["crash"], sr, t, 5.0, 60.0)
        bi = _find_bar_idx(t)
        hh_cands.append((i, t, pk, rw, sustain, lo_hi, pk_cr, bi, prob))
        sustains_by_bar.setdefault(bi, []).append(sustain)

    bar_med_sustain = {bi: float(np.median(v)) if v else 0.0 for bi, v in sustains_by_bar.items()}

    for i, t, pk, rw, sustain, lo_hi, pk_cr, bi, prob in hh_cands:
        rd_rms = _window_rms(audio["ride"], sr, t, 5.0, 30.0)
        hh_rms = max(rw, 1e-7)
        cr_rms = _window_rms(audio["crash"], sr, t, 5.0, 30.0)
        rd_db = float(20.0 * np.log10(rd_rms + 1e-9))

        in_ride_bar = (
            song_has_ride
            and not bar_is_offbeat.get(bi, False)
            and bar_ride_dbs.get(bi, -80.0) >= ride_floor_db
            and bar_ride_hh_ratios.get(bi, 0.0) >= ride_bar_ratio_thr
        )
        is_rd_dominant = (
            song_has_ride
            and rd_db >= ride_floor_db
            and rd_rms > 0.55 * cr_rms
            and (
                (ev.at(t, "CY") >= 0.15 and rd_rms >= 0.85 * max(cr_rms, hh_rms))
                or rd_rms >= ride_dom_ratio_thr * max(cr_rms, hh_rms)
            )
        )
        is_rd_bar_cand = (
            song_has_ride
            and in_ride_bar
            and rd_rms >= ride_hit_ratio_thr * hh_rms
            and cr_rms < 1.35 * max(rd_rms, hh_rms)
        )
        if (is_rd_dominant or is_rd_bar_cand) and not _hat_in_ride_stem(t):
            rd_pre = _window_rms(y_ride_f, sr, t - 0.022, 12.0, 12.0)
            rd_att = _window_rms(y_ride_f, sr, t + 0.015, 15.0, 18.0)
            if rd_att >= 1.45 * max(rd_pre, 1e-5):
                rd_pk = max(_window_peak(audio["ride"], sr, t, 5.0, 35.0), 0.5 * pk)
                vel = _scale_velocity(rd_pk, ride_p90, 68, 118)
                out.append(RawHit("ride", _classify_ride(audio["ride"], sr, t), t, rd_pk, rd_rms, vel, confidence=round(0.75 + 0.20 * prob, 3)))
                emitted_ride_times.append(t)
                continue
            if is_rd_dominant:
                continue

        bf = bar_frames[bi] if 0 <= bi < len(bar_frames) else None
        is_beat1 = bf is not None and abs(t - bf["start_sec"]) < 0.11
        is_finale_b1 = bi == last_active_bar_idx and is_beat1
        has_snare_near = _has_concurrent_hit(t, snare_times, 0.025)
        is_off_b = bar_is_offbeat.get(bi, False)

        if crash_is_clean:
            cr_pre = _window_rms(audio["crash"], sr, t - 0.022, 12.0, 12.0)
            cr_att = _window_rms(audio["crash"], sr, t + 0.015, 15.0, 20.0)
            hh_att = _window_rms(audio["hh"], sr, t + 0.015, 15.0, 20.0)
            is_crash = (
                cr_att >= 1.45 * max(cr_pre, 1e-4)
                and cr_att >= 0.70 * max(hh_att, 1e-4)
                and pk_cr >= max(0.012, 0.22 * crash_p95_active)
                and not _has_concurrent_hit(t, ad_cym_times_sorted, 0.045)
            ) or (is_finale_b1 and pk_cr >= 0.15 * crash_p95_active and sustain >= 0.78)
        else:
            is_wash_bar = (
                not is_off_b
                and len(bar_hc_dbs) >= 8
                and bar_hc_dbs.get(bi, -90.0) >= p82_hc_db
                and bar_med_sustain.get(bi, 0.0) >= 0.65
            )
            recent_cr = any(0.0 < (t - ct) < 0.85 for ct in emitted_crash_sorted)
            has_fresh_cym_rise = True
            if recent_cr and not is_wash_bar:
                hc_pre = _window_rms(y_hc, sr, t - 0.015, 10.0, 10.0)
                hc_att = _window_rms(y_hc, sr, t + 0.016, 16.0, 16.0)
                cr_pre = _window_rms(audio["crash"], sr, t - 0.015, 10.0, 10.0)
                cr_att = _window_rms(audio["crash"], sr, t + 0.016, 16.0, 16.0)
                has_fresh_cym_rise = (hc_att >= 1.25 * max(hc_pre, 1e-4)) or (
                    cr_att >= 1.25 * max(cr_pre, 1e-4) and cr_att >= 0.005
                )

            if is_off_b and not is_beat1:
                is_crash = False
            else:
                is_crash = (
                    (is_wash_bar and sustain >= 0.65)
                    or (is_finale_b1 and sustain >= 0.75)
                    or (
                        not has_snare_near
                        and has_fresh_cym_rise
                        and (
                            (
                                is_beat1
                                and (
                                    (pk_cr >= max(0.0025, 0.12 * max(crash_p95_active, 0.01)) and sustain >= 0.78)
                                    or (sustain >= 0.80 and lo_hi >= 0.075)
                                )
                            )
                            or (
                                not is_beat1
                                and pk_cr >= max(0.005, 0.35 * crash_p95_active)
                                and pk_cr >= 0.35 * pk
                                and sustain >= 0.82
                            )
                        )
                    )
                )
            # Sustain alone cannot tell a washy open hi-hat from a crash when the crash stem is weak.
            if is_crash and ev.at(t, "CY") < promote_min_cy:
                is_crash = False
            # A masked crash still lifts ADTOF's CY well above the hi-hat pattern's (~0.04) even when the
            # sustain/beat rules above do not fire (e.g. crash together with the snare).
            if not is_crash and not (is_off_b and not is_beat1) and ev.available:
                a_cy = ev.at(t, "CY")
                if a_cy >= relative_min_cy and a_cy >= CRASH_RELATIVE_MIN_RATIO * max(ev.at(t, "HH"), 0.02):
                    is_crash = True

        if is_crash and not _has_concurrent_hit(t, emitted_crash_sorted, 0.048):
            vel = _scale_velocity(pk, hh_p90, 92, 126)
            out.append(RawHit("crash", "CR", t, pk, rw, vel, confidence=round(0.76 + 0.20 * prob, 3)))
            emitted_crash_times.append(t)
            emitted_crash_sorted = sorted(emitted_crash_times)
            if is_finale_b1 and pk >= 0.65 * hh_p90:
                out.append(RawHit("crash", "CR2", t, pk, rw, vel, confidence=0.88))
        else:
            voice = _classify_hihat(audio["hh"], sr, valid_hh_times, i, hh_med, sustain=sustain)
            vel = _scale_velocity(pk, hh_p90, 48 if voice == "HF" else 65, 114)
            out.append(RawHit("hh", voice, t, pk, rw, vel, confidence=round(0.76 + 0.22 * prob, 3)))

    # D. Rescue clear Ride strikes not covered by emitted Ride/HH/Crash
    if song_has_ride:
        covered_sorted = sorted(emitted_ride_times + valid_hh_times + emitted_crash_times)
        for t, pk, rw in raw_ride:
            if _in_rc_interval(t) or _has_concurrent_hit(t, covered_sorted, 0.065):
                continue
            bi_rd = _find_bar_idx(t)
            if bar_is_offbeat.get(bi_rd, False):
                continue
            near_prev_cov = [pt for pt in covered_sorted if 0.0 < (t - pt) < 0.125]
            if near_prev_cov:
                cym_val = _valley_rms(y_cym_f, sr, near_prev_cov[-1], t, prev_guard_ms=18.0)
                cym_att = _window_rms(y_cym_f, sr, t + 0.014, 14.0, 14.0)
                if cym_att < 1.60 * max(cym_val, 1e-4):
                    continue
            rd_pre = _window_rms(audio["ride"], sr, t - 0.022, 12.0, 12.0)
            rd_att = _window_rms(audio["ride"], sr, t + 0.015, 15.0, 20.0)
            hh_rms = _window_rms(audio["hh"], sr, t, 5.0, 30.0)
            cr_rms = _window_rms(audio["crash"], sr, t, 5.0, 30.0)
            rd_db = float(20.0 * np.log10(rw + 1e-9))
            is_ride_bar = (
                bar_ride_dbs.get(bi_rd, -80.0) >= ride_floor_db + 1.0
                and bar_ride_hh_ratios.get(bi_rd, 0.0) >= ride_bar_ratio_thr
            )
            if (
                ev.cym(t) >= RESCUE_MIN_ACT["CYM"]
                and rd_db >= ride_floor_db + 2.0
                and rd_att >= 1.35 * max(rd_pre, 1e-4)
                and (
                    (is_ride_bar and rw >= max(0.75, ride_hit_ratio_thr) * max(hh_rms, cr_rms))
                    or rw >= ride_dom_ratio_thr * max(hh_rms, cr_rms)
                )
            ):
                out.append(RawHit("ride", _classify_ride(audio["ride"], sr, t), t, pk, rw, _scale_velocity(pk, ride_p90, 68, 118), confidence=0.84))

    out = _demote_hat_like_crashes(out, ev, audio, sr, hh_med, hh_p90)
    if clean_drums:
        out = _demote_ringing_crashes(out, ev, audio, sr, hh_med, hh_p90)
    return out


def _promote_mix_crashes(hits: list[RawHit], ev_mix: _Evidence, audio: dict[str, np.ndarray], sr: int) -> list[RawHit]:
    """Relabel HO as CR where the unseparated mix sounds like a cymbal and not a hi-hat."""
    crash_times = sorted(h.time_sec for h in hits if h.voice == "CR")
    out: list[RawHit] = []
    for h in hits:
        if (
            h.voice == "HO"
            and ev_mix.at(h.time_sec, "CY") >= MIX_CRASH_MIN_CY
            and ev_mix.at(h.time_sec, "HH") < MIX_CRASH_MAX_HH
            and 20.0 * np.log10(
                (_window_rms(audio["crash"], sr, h.time_sec, 5.0, 30.0) + 1e-9)
                / (_window_rms(audio["hh"], sr, h.time_sec, 5.0, 30.0) + 1e-9)
            )
            >= MIX_CRASH_MIN_STEM_DB
        ):
            if _has_concurrent_hit(h.time_sec, crash_times, 0.035):
                continue
            h = RawHit("crash", "CR", h.time_sec, h.peak, h.rms_win, max(h.vel, 96), confidence=h.confidence)
        out.append(h)
    return out


def _reroute_mix_snares(
    tom_hits: list[RawHit], snare_times: list[float], ev_mix: _Evidence
) -> tuple[list[RawHit], list[RawHit]]:
    """Split tom hits into (kept toms, new snares) using the mix model; drop ones a snare already covers."""
    st = sorted(snare_times)
    toms: list[RawHit] = []
    snares: list[RawHit] = []
    for h in tom_hits:
        sd = ev_mix.at(h.time_sec, "SD")
        if sd >= MIX_SNARE_MIN_SD and sd >= MIX_SNARE_OVER_TT * ev_mix.at(h.time_sec, "TT"):
            covered = _has_concurrent_hit(h.time_sec, st, 0.035)
            trace.record("hit",h.time_sec,h.voice,"mix_snare","rejected" if covered else "rerouted",
                         target="SD",scores={"SD":sd,"TT":ev_mix.at(h.time_sec,"TT")})
            if not covered:
                snares.append(RawHit("snare", "SD", h.time_sec, h.peak, h.rms_win, h.vel, confidence=h.confidence))
            continue
        toms.append(h)
    return toms, snares


def _tuplet_by_beat(bar: BarData) -> dict[int, TupletGroup]:
    return {tg.beat: tg for tg in bar.tuplets}


def _quarter_slot_list(
    bar: BarData,
    beat_idx: int,
    tmap: dict[int, TupletGroup],
) -> Optional[list[HitEvent]]:
    if beat_idx in tmap:
        hits = tmap[beat_idx].hits
        return hits[0] if hits else None
    s = beat_idx * 4
    return bar.grid_16[s] if s < len(bar.grid_16) else None


def _set_quarter_slot_list(
    bar: BarData,
    beat_idx: int,
    tmap: dict[int, TupletGroup],
    events: list[HitEvent],
) -> None:
    if beat_idx in tmap:
        if tmap[beat_idx].hits:
            tmap[beat_idx].hits[0] = events
    else:
        s = beat_idx * 4
        if s < len(bar.grid_16):
            bar.grid_16[s] = events


def _offbeat_slot_list(
    bar: BarData,
    beat_idx: int,
    tmap: dict[int, TupletGroup],
) -> Optional[list[HitEvent]]:
    if beat_idx in tmap:
        tg = tmap[beat_idx]
        if tg.division in (6, 8):
            mid = tg.division // 2
            return tg.hits[mid] if mid < len(tg.hits) else None
        return None
    s = beat_idx * 4 + 2
    return bar.grid_16[s] if s < len(bar.grid_16) else None


def _all_bar_events(bar: BarData) -> list[HitEvent]:
    return [e for sl in bar.grid_16 for e in sl] + [
        e for tg in bar.tuplets for sl in tg.hits for e in sl
    ]


def _demote_ringing_crashes(
    hits: list[RawHit],
    ev: _Evidence,
    audio: dict[str, np.ndarray],
    sr: int,
    hh_med: float,
    hh_p90: float,
) -> list[RawHit]:
    """Isolated drums only: a crash inside the previous crash's ring needs its own clear cymbal strike.

    Otherwise it is a hi-hat when ADTOF hears a trace of one (open hats under a crash), or just the ring.
    """
    y_hc = audio["hh"] + audio["crash"]
    hat_times = sorted(h.time_sec for h in hits if h.voice in ("HH", "HO", "HF"))
    kept_crash_times: list[float] = []
    last_crash = -1e9
    out: list[RawHit] = []
    for h in sorted(hits, key=lambda x: x.time_sec):
        t = h.time_sec
        if h.voice == "CR2":
            if _has_concurrent_hit(t, kept_crash_times, 0.002):
                out.append(h)
            continue
        if h.voice != "CR":
            out.append(h)
            continue
        if t - last_crash > CLEAN_CRASH_RING_SEC or ev.at(t, "CY") >= CLEAN_CRASH_RESTRIKE_MIN_CY:
            out.append(h)
            kept_crash_times.append(t)
            last_crash = t
            continue
        if ev.at(t, "HH") < RESCUE_MIN_ACT["CYM"] or _has_concurrent_hit(t, hat_times, 0.035):
            continue
        out.append(_crash_as_hat(h, hat_times, audio["hh"], y_hc, sr, hh_med, hh_p90))
    return out


def _crash_as_hat(
    h: RawHit, hat_times: list[float], y_hh: np.ndarray, y_hc: np.ndarray, sr: int, hh_med: float, hh_p90: float
) -> RawHit:
    t = h.time_sec
    times = sorted(hat_times + [t])
    i = times.index(t)
    sustain, _ = _compute_cymbal_sustain_and_body(y_hc, sr, t, times[i + 1] if i + 1 < len(times) else t + 0.45)
    voice = _classify_hihat(y_hh, sr, times, i, hh_med, sustain=sustain)
    vel = _scale_velocity(h.peak, hh_p90, 48 if voice == "HF" else 65, 114)
    return RawHit("hh", voice, t, h.peak, h.rms_win, vel, confidence=h.confidence)


def _demote_hat_like_crashes(
    hits: list[RawHit],
    ev: _Evidence,
    audio: dict[str, np.ndarray],
    sr: int,
    hh_med: float,
    hh_p90: float,
) -> list[RawHit]:
    """Relabel as hi-hat a crash that ADTOF hears as a hi-hat and whose crash stem is near silent for this song."""
    crashes = [h for h in hits if h.voice == "CR"]
    if not ev.available or not crashes:
        return hits
    y_cr = _bandpass(audio["crash"], sr, 3000.0, 15000.0)

    def level_db(t: float) -> float:
        seg = y_cr[max(0, int(t * sr)) : int((t + 0.3) * sr)]
        return float(20.0 * np.log10(np.sqrt(np.mean(seg**2)) + 1e-9)) if len(seg) else -180.0

    confirmed = [level_db(h.time_sec) for h in crashes if ev.at(h.time_sec, "CY") >= 0.5]
    if len(confirmed) < CRASH_BASELINE_MIN_COUNT:
        return hits
    floor_db = float(np.percentile(confirmed, 10)) - CRASH_LEVEL_MARGIN_DB
    y_hc = audio["hh"] + audio["crash"]
    hat_times = sorted(h.time_sec for h in hits if h.voice in ("HH", "HO", "HF"))
    demoted: list[float] = []
    out: list[RawHit] = []
    for h in sorted(hits, key=lambda x: x.time_sec):
        t = h.time_sec
        if h.voice == "CR2" and _has_concurrent_hit(t, demoted, 0.002):
            continue
        if (
            h.voice == "CR"
            and ev.at(t, "HH") >= HAT_LIKE_CRASH_MIN_HH
            and ev.at(t, "CY") < HAT_LIKE_CRASH_MAX_CY
            and level_db(t) < floor_db
        ):
            demoted.append(t)
            if not _has_concurrent_hit(t, hat_times, 0.035):
                out.append(_crash_as_hat(h, hat_times, audio["hh"], y_hc, sr, hh_med, hh_p90))
            continue
        out.append(h)
    return out


def _bar_dominant_cymbal(
    bar: BarData,
    keep_voices: tuple[str, ...],
) -> Optional[VoiceCode]:
    counts: dict[str, int] = {}
    for slot_i, sl in enumerate(bar.grid_16):
        if slot_i == 0:
            continue
        for e in sl:
            if e.v in keep_voices:
                counts[e.v] = counts.get(e.v, 0) + 1
    for tg in bar.tuplets:
        for slot_i, sl in enumerate(tg.hits):
            if tg.beat == 0 and slot_i == 0:
                continue
            for e in sl:
                if e.v in keep_voices:
                    counts[e.v] = counts.get(e.v, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]  # type: ignore[return-value]


def _beat_offbeat_midpoint(bar: BarData, beat_idx: int) -> float:
    bts = bar.beat_times
    t_cur = bts[beat_idx]
    t_nxt = bts[beat_idx + 1] if beat_idx + 1 < len(bts) else bar.end_sec
    return 0.5 * (t_cur + t_nxt)


def _recover_wash_cymbal_beats(
    bars: list[BarData],
    audio: dict[str, np.ndarray],
    y_hh_f: np.ndarray,
    y_cym_f: np.ndarray,
    bar_is_offbeat: dict[int, bool],
    cym_ref_db: float,
    hc_p95: float,
    ev: _Evidence,
    sr: int,
    mix: Optional[_Evidence] = None,
) -> None:
    """Enforce offbeat groove hygiene and recover masked quarter/offbeat cymbal ostinatos.

    A recovered cymbal still needs a trace of a strike (ADTOF HH/CY activation or a fresh rise in the
    cymbal band): energy alone is often just the previous crash/open hi-hat still ringing.
    """
    y_hc = audio["hh"] + audio["crash"]
    y_cym = y_hc + audio["ride"]

    def _has_strike(t: float) -> bool:
        return ev.cym(t) >= RESCUE_MIN_ACT["CYM"] or _cym_attack_db(y_cym_f, sr, t) >= 2.5
    keep_voices = ("HO", "HH", "RD", "RB", "CR")
    all_cym_voices = ("HH", "HO", "HF", "RD", "RB", "CR", "CR2", "RC")
    tom_voices = ("T1", "T2", "FT")

    # Pass 1: Offbeat-dominant groove cleanup (prune tail bleed on on-beats & rescue masked 3/4 offbeats)
    init_off_groove: list[bool] = []
    init_off_c: list[int] = []
    init_tom_c: list[int] = []
    init_off_dom: list[Optional[VoiceCode]] = []
    for idx, bar in enumerate(bars):
        tmap = _tuplet_by_beat(bar)
        n_beats = max(0, len(bar.grid_16) // 4)
        off_c = sum(
            1
            for bt in range(n_beats)
            if (sl := _offbeat_slot_list(bar, bt, tmap)) is not None
            and any(e.v in all_cym_voices for e in sl)
        )
        on234_c = sum(
            1
            for bt in range(1, n_beats)
            if (sl := _quarter_slot_list(bar, bt, tmap)) is not None
            and any(e.v in all_cym_voices for e in sl)
        )
        tom_c = sum(1 for e in _all_bar_events(bar) if e.v in tom_voices)
        init_off_c.append(off_c)
        init_tom_c.append(tom_c)
        init_off_groove.append(bool(bar_is_offbeat.get(idx, False) or (off_c >= 3 and on234_c <= 1)))

        off_counts: dict[str, int] = {}
        for s in (2, 6, 10, 14):
            if s < len(bar.grid_16):
                for e in bar.grid_16[s]:
                    if e.v in ("HO", "HH"):
                        off_counts[e.v] = off_counts.get(e.v, 0) + 1
        dom_off: Optional[VoiceCode] = (
            max(off_counts.items(), key=lambda kv: kv[1])[0]  # type: ignore[assignment]
            if off_counts
            else None
        )
        init_off_dom.append(dom_off)

    for idx, bar in enumerate(bars):
        if bar.is_tacet or init_tom_c[idx] >= 3:
            continue
        adj_off = (idx > 0 and bar_is_offbeat.get(idx - 1, False)) or (
            idx + 1 < len(bars) and bar_is_offbeat.get(idx + 1, False)
        )
        if not (init_off_groove[idx] or (init_off_c[idx] >= 3 and adj_off)):
            continue

        bts = bar.beat_times
        if len(bts) >= 2:
            off_med = float(
                np.median([_window_peak(y_hc, sr, _beat_offbeat_midpoint(bar, k), 8.0, 32.0) for k in range(len(bts))])
            )
        else:
            off_med = 0.0

        is_off_cur = bar_is_offbeat.get(idx, False)
        protected = open_hat_eighths(bar, ev, mix)
        for s in (0, 4, 8, 12):
            if s >= len(bar.grid_16):
                continue
            kept_evs: list[HitEvent] = []
            for e in bar.grid_16[s]:
                if e.v not in ("HH", "HO"):
                    kept_evs.append(e)
                    continue
                bt_i = s // 4
                t_ev = e.time_sec if e.time_sec is not None else (bts[bt_i] if bt_i < len(bts) else bar.start_sec)
                pk_ev = _window_peak(y_hc, sr, t_ev, 5.0, 35.0)
                pre_ev = _window_rms(y_hh_f, sr, t_ev - 0.025, 12.0, 12.0)
                att_ev = _window_rms(y_hh_f, sr, t_ev + 0.014, 14.0, 14.0)
                att_ratio = att_ev / max(pre_ev, 1e-5)
                is_tail_bleed = (att_ratio < 1.15 and pk_ev < 0.90 * max(off_med, 1e-5)) or (
                    is_off_cur
                    and pk_ev < 0.72 * max(off_med, 1e-5)
                    and att_ratio < 2.2
                    and (s != 0 or att_ratio < 1.15)
                )
                if not is_tail_bleed or (s in protected and e.v == "HO"):
                    kept_evs.append(e)
            bar.grid_16[s] = kept_evs

        if is_off_cur and not bar.tuplets and len(bts) >= 4:
            present_off = [s for s in (2, 6, 10, 14) if s < len(bar.grid_16) and any(e.v in all_cym_voices for e in bar.grid_16[s])]
            if len(present_off) == 3:
                s_miss = next(s for s in (2, 6, 10, 14) if s not in present_off)
                t_off = _beat_offbeat_midpoint(bar, s_miss // 4)
                pk_off = _window_peak(y_cym, sr, t_off, 16.0, 36.0)
                rms_db = float(20.0 * np.log10(_window_rms(y_cym, sr, t_off, 16.0, 50.0) + 1e-9))
                if pk_off >= 0.28 * max(hc_p95, 0.01) and rms_db >= cym_ref_db - 14.0 and _has_strike(t_off):
                    off_v: VoiceCode = (
                        init_off_dom[idx]
                        or (init_off_dom[idx - 1] if idx > 0 else None)
                        or (init_off_dom[idx + 1] if idx + 1 < len(bars) else None)
                        or "HH"
                    )
                    bar.grid_16[s_miss] = _limit_slot_limbs(
                        bar.grid_16[s_miss] + [HitEvent(v=off_v, vel=90, time_sec=round(t_off, 4), confidence=0.78)]
                    )

    # Pass 2: Quarter-beat ostinato recovery across standard bars (including division=8 beats)
    q_cym_counts: list[int] = []
    bar_dom_cym: list[Optional[VoiceCode]] = []
    eligible: list[bool] = []
    is_off_groove_list: list[bool] = []

    for idx, bar in enumerate(bars):
        tmap = _tuplet_by_beat(bar)
        n_beats = max(0, len(bar.grid_16) // 4)
        qc = sum(
            1
            for bt in range(n_beats)
            if (sl := _quarter_slot_list(bar, bt, tmap)) is not None
            and any(e.v in all_cym_voices for e in sl)
        )
        q_cym_counts.append(qc)
        bar_dom_cym.append(_bar_dominant_cymbal(bar, keep_voices))

        all_evs = _all_bar_events(bar)
        tom_count = sum(1 for e in all_evs if e.v in tom_voices)
        has_rc = any(e.v == "RC" for e in all_evs)
        has_real_tuplet = any(tg.division in (3, 6) for tg in bar.tuplets)

        off_c = sum(
            1
            for bt in range(n_beats)
            if (sl := _offbeat_slot_list(bar, bt, tmap)) is not None
            and any(e.v in all_cym_voices for e in sl)
        )
        on234_c = sum(
            1
            for bt in range(1, n_beats)
            if (sl := _quarter_slot_list(bar, bt, tmap)) is not None
            and any(e.v in all_cym_voices for e in sl)
        )
        is_off_groove = bar_is_offbeat.get(idx, False) or (off_c >= 3 and on234_c <= 1)
        is_off_groove_list.append(is_off_groove)
        eligible.append(
            not bar.is_tacet
            and bar.feel == "standard"
            and not has_rc
            and tom_count <= 2
            and not has_real_tuplet
            and not is_off_groove
        )

    for idx, bar in enumerate(bars):
        if not eligible[idx]:
            continue
        tmap = _tuplet_by_beat(bar)
        n_beats = min(len(bar.beat_times), len(bar.grid_16) // 4)
        sl_b2 = _quarter_slot_list(bar, 1, tmap) if n_beats >= 2 else None
        sl_b4 = _quarter_slot_list(bar, 3, tmap) if n_beats >= 4 else None
        has_b24_snare = (
            sl_b2 is not None
            and sl_b4 is not None
            and any(e.v in ("SD", "SR") for e in sl_b2)
            and any(e.v in ("SD", "SR") for e in sl_b4)
        )
        adj_dense = (idx > 0 and eligible[idx - 1] and q_cym_counts[idx - 1] >= 3) or (
            idx + 1 < len(bars) and eligible[idx + 1] and q_cym_counts[idx + 1] >= 3
        )
        if not (q_cym_counts[idx] >= 2 or (has_b24_snare and adj_dense)):
            continue

        all_evs = _all_bar_events(bar)
        total_bar_cyms = sum(1 for e in all_evs if e.v in all_cym_voices)
        b4_toms = (
            sum(1 for sl in tmap[3].hits for e in sl if e.v in tom_voices)
            if 3 in tmap
            else sum(1 for sl in bar.grid_16[12:16] for e in sl if e.v in tom_voices)
        )
        v_dom: VoiceCode = (
            bar_dom_cym[idx]
            or (bar_dom_cym[idx - 1] if idx > 0 else None)
            or (bar_dom_cym[idx + 1] if idx + 1 < len(bars) else None)
            or "HO"
        )

        for beat_idx in range(n_beats):
            if beat_idx in tmap and tmap[beat_idx].division != 8:
                continue
            target = _quarter_slot_list(bar, beat_idx, tmap)
            if target is None:
                continue
            if any(e.v in all_cym_voices or e.v in tom_voices for e in target):
                continue
            if beat_idx == 3 and b4_toms >= 2:
                continue

            s = beat_idx * 4
            if (
                total_bar_cyms <= 5
                and s > 0
                and (beat_idx - 1) not in tmap
                and any(e.v in all_cym_voices for e in bar.grid_16[s - 1])
            ):
                continue

            t_beat = bar.beat_times[beat_idx]
            pk = _window_peak(y_cym, sr, t_beat, 20.0, 40.0)
            rms_db = float(20.0 * np.log10(_window_rms(y_cym, sr, t_beat, 20.0, 60.0) + 1e-9))
            has_snare_here = any(e.v in ("SD", "SR") for e in target)

            if not has_snare_here:
                t_off = _beat_offbeat_midpoint(bar, beat_idx)
                pk_off = _window_peak(y_cym, sr, t_off, 12.0, 32.0)
                if pk < 0.14 * max(hc_p95, 0.01) and pk_off >= 2.2 * max(pk, 1e-5):
                    continue

            if s in (4, 12) and has_snare_here and (
                q_cym_counts[idx] == 3 or (q_cym_counts[idx] >= 2 and adj_dense)
            ):
                ok = pk >= 0.08 * max(hc_p95, 0.01) and rms_db >= cym_ref_db - 24.0
            elif q_cym_counts[idx] == 3:
                ok = pk >= 0.18 * max(hc_p95, 0.01) and rms_db >= cym_ref_db - 18.0
            else:
                ok = pk >= 0.30 * max(hc_p95, 0.01) and rms_db >= cym_ref_db - 14.0

            if ok and _has_strike(t_beat):
                updated = _limit_slot_limbs(
                    target + [HitEvent(v=v_dom, vel=92, time_sec=round(t_beat, 4), confidence=0.78)]
                )
                _set_quarter_slot_list(bar, beat_idx, tmap, updated)

    # Pass 3: Post-recovery trailing-16th wash echo pruner on fast quarter-keeping grooves
    for bar in bars:
        if bar.is_tacet or bar.tuplets or len(bar.grid_16) < 16:
            continue
        slot_dur = (bar.end_sec - bar.start_sec) / float(len(bar.grid_16))
        if slot_dur > 0.115:
            continue
        q_cym_now = sum(
            1 for qs in (0, 4, 8, 12) if any(e.v in all_cym_voices for e in bar.grid_16[qs])
        )
        off8_cym_now = sum(
            1 for os_i in (2, 6, 10, 14) if any(e.v in all_cym_voices for e in bar.grid_16[os_i])
        )
        if q_cym_now < 3 or off8_cym_now != 0:
            continue

        bts = bar.beat_times
        for s in (1, 5, 9, 13):
            if not bar.grid_16[s]:
                continue
            prev_cyms = [e for e in bar.grid_16[s - 1] if e.v in ("HH", "HO", "RD", "RB", "CR", "CR2")]
            if not prev_cyms:
                continue
            bt_i = (s - 1) // 4
            prev_t = (
                prev_cyms[0].time_sec
                if prev_cyms[0].time_sec is not None
                else (bts[bt_i] if bt_i < len(bts) else bar.start_sec)
            )
            kept_s: list[HitEvent] = []
            for e in bar.grid_16[s]:
                if e.v not in ("HH", "HO", "RD", "RB", "CR") or e.confidence > 0.90:
                    kept_s.append(e)
                    continue
                t_ev = e.time_sec if e.time_sec is not None else (prev_t + slot_dur)
                if 0.0 < (t_ev - prev_t) < 0.135:
                    cym_val = _valley_rms(y_cym_f, sr, prev_t, t_ev, prev_guard_ms=16.0)
                    cym_att = _window_rms(y_cym_f, sr, t_ev + 0.014, 14.0, 14.0)
                    if cym_att < 2.35 * max(cym_val, 1e-4):
                        continue
                kept_s.append(e)
            bar.grid_16[s] = kept_s


def _smooth_cymbal_consistency(
    bars: list[BarData],
    audio: dict[str, np.ndarray],
    bar_is_offbeat: dict[int, bool],
    sr: int,
) -> None:
    """Remove isolated stray Ride hits, stabilize Ride sections, and smooth borderline HH->HO flicker."""
    all_cym_voices = ("HH", "HO", "HF", "RD", "RB", "CR", "CR2", "RC")
    rd_counts: list[int] = []
    hh_ho_counts: list[int] = []
    bar_ride_hh_ratios: list[float] = []
    dom_hh_voices: list[VoiceCode] = []
    is_ride_dom: list[bool] = []

    for bar in bars:
        evs = _all_bar_events(bar)
        rd_c = sum(1 for e in evs if e.v in ("RD", "RB"))
        hh_c = sum(1 for e in evs if e.v == "HH")
        ho_c = sum(1 for e in evs if e.v == "HO")
        rd_counts.append(rd_c)
        hh_ho_counts.append(hh_c + ho_c)
        dom_hh_voices.append("HO" if ho_c > hh_c else "HH")
        is_ride_dom.append(rd_c >= 2 and rd_c >= (hh_c + ho_c))

        s0 = max(0, int(bar.start_sec * sr))
        s1 = min(len(audio["ride"]), int(bar.end_sec * sr))
        seg_rd = audio["ride"][s0:s1]
        seg_hh = audio["hh"][s0:s1]
        rd_rms = float(np.sqrt(np.mean(seg_rd ** 2))) if len(seg_rd) else 0.0
        hh_rms = float(np.sqrt(np.mean(seg_hh ** 2))) if len(seg_hh) else 0.0
        bar_ride_hh_ratios.append(rd_rms / max(hh_rms, 1e-9))

    # Rule 1 & Rule 2: Stray RD -> HH/HO and Ride-section continuity
    for idx, bar in enumerate(bars):
        if bar.is_tacet:
            continue
        prev_rd = idx > 0 and is_ride_dom[idx - 1]
        next_rd = idx + 1 < len(bars) and is_ride_dom[idx + 1]
        if rd_counts[idx] <= 1 and hh_ho_counts[idx] >= 2 and bar_ride_hh_ratios[idx] < 0.50 and not prev_rd and not next_rd:
            rep_v = dom_hh_voices[idx]
            for s_i, sl in enumerate(bar.grid_16):
                changed = False
                for e in sl:
                    if e.v in ("RD", "RB"):
                        e.v = rep_v
                        changed = True
                if changed:
                    bar.grid_16[s_i] = _limit_slot_limbs(sl)
            for tg in bar.tuplets:
                for s_i, sl in enumerate(tg.hits):
                    changed = False
                    for e in sl:
                        if e.v in ("RD", "RB"):
                            e.v = rep_v
                            changed = True
                    if changed:
                        tg.hits[s_i] = _limit_slot_limbs(sl)
        elif is_ride_dom[idx] or (prev_rd and next_rd and bar_ride_hh_ratios[idx] >= 0.45):
            for s in (0, 4, 8, 12):
                if s >= len(bar.grid_16) or any(e.v == "CR" for e in bar.grid_16[s]):
                    continue
                bt_i = s // 4
                for e in bar.grid_16[s]:
                    if e.v in ("HH", "HO"):
                        t_ev = (
                            e.time_sec
                            if e.time_sec is not None
                            else (bar.beat_times[bt_i] if bt_i < len(bar.beat_times) else bar.start_sec)
                        )
                        rd_rms = _window_rms(audio["ride"], sr, t_ev, 5.0, 30.0)
                        hh_rms = _window_rms(audio["hh"], sr, t_ev, 5.0, 30.0)
                        if rd_rms >= 0.20 * max(hh_rms, 1e-6):
                            e.v = "RD"

    # Rule 3: Borderline HH -> HO temporal smoothing using exact inter-cymbal decay windows
    all_cym_ts: list[float] = []
    for bar in bars:
        if bar.is_tacet:
            continue
        dur = max(0.2, bar.end_sec - bar.start_sec)
        n_slots = max(1, len(bar.grid_16))
        for s_i, sl in enumerate(bar.grid_16):
            for e in sl:
                if e.v in all_cym_voices:
                    all_cym_ts.append(e.time_sec if e.time_sec is not None else (bar.start_sec + dur * s_i / n_slots))
        for tg in bar.tuplets:
            b_start = bar.beat_times[tg.beat] if tg.beat < len(bar.beat_times) else bar.start_sec
            b_end = bar.beat_times[tg.beat + 1] if tg.beat + 1 < len(bar.beat_times) else bar.end_sec
            for s_i, sl in enumerate(tg.hits):
                for e in sl:
                    if e.v in all_cym_voices:
                        all_cym_ts.append(e.time_sec if e.time_sec is not None else (b_start + (b_end - b_start) * s_i / tg.division))
    all_cym_ts.sort()

    def _next_cym_time(t_ev: float) -> float:
        pos = bisect.bisect_right(all_cym_ts, t_ev + 0.005)
        return all_cym_ts[pos] if pos < len(all_cym_ts) else (t_ev + 0.45)

    n_bars = len(bars)
    orig_off_hh: list[int] = []
    orig_off_ho: list[int] = []
    orig_q_hh: list[int] = []
    orig_q_ho: list[int] = []
    is_off_groove_list: list[bool] = []

    for idx, bar in enumerate(bars):
        tmap = _tuplet_by_beat(bar)
        n_beats = max(0, len(bar.grid_16) // 4)
        off_c = sum(
            1
            for bt in range(n_beats)
            if (sl := _offbeat_slot_list(bar, bt, tmap)) is not None
            and any(e.v in all_cym_voices for e in sl)
        )
        on234_c = sum(
            1
            for bt in range(1, n_beats)
            if (sl := _quarter_slot_list(bar, bt, tmap)) is not None
            and any(e.v in all_cym_voices for e in sl)
        )
        is_off_groove_list.append(bool(bar_is_offbeat.get(idx, False) or (off_c >= 3 and on234_c <= 1)))

        oh = oo = qh = qo = 0
        for s in (2, 6, 10, 14):
            if s < len(bar.grid_16):
                for e in bar.grid_16[s]:
                    if e.v == "HH":
                        oh += 1
                    elif e.v == "HO":
                        oo += 1
        for bt in range(n_beats):
            sl = _quarter_slot_list(bar, bt, tmap)
            if sl:
                for e in sl:
                    if e.v == "HH":
                        qh += 1
                    elif e.v == "HO":
                        qo += 1
        orig_off_hh.append(oh)
        orig_off_ho.append(oo)
        orig_q_hh.append(qh)
        orig_q_ho.append(qo)

    y_hc = audio["hh"] + audio["crash"]
    for idx, bar in enumerate(bars):
        if bar.is_tacet:
            continue
        tmap = _tuplet_by_beat(bar)
        n_beats = max(0, len(bar.grid_16) // 4)
        if is_off_groove_list[idx]:
            lo = max(0, idx - 1)
            hi = min(n_bars - 1, idx + 1)
            win_ho = sum(orig_off_ho[j] for j in range(lo, hi + 1))
            win_hh = sum(orig_off_hh[j] for j in range(lo, hi + 1))
            if win_ho >= 3 and win_ho >= 0.50 * (win_ho + win_hh):
                for s in (2, 6, 10, 14):
                    if s >= len(bar.grid_16):
                        continue
                    for e in bar.grid_16[s]:
                        if e.v == "HH":
                            t_ev = e.time_sec if e.time_sec is not None else _beat_offbeat_midpoint(bar, s // 4)
                            _, _, decay_ms, _ = _hihat_decay_metrics(audio["hh"], sr, t_ev, _next_cym_time(t_ev))
                            if decay_ms >= 155.0:
                                e.v = "HO"
        else:
            prev_ho_dom = idx > 0 and orig_q_ho[idx - 1] > orig_q_hh[idx - 1]
            next_ho_dom = idx + 1 < n_bars and orig_q_ho[idx + 1] > orig_q_hh[idx + 1]
            bar_ho = orig_q_ho[idx] + orig_off_ho[idx]
            bar_hh = orig_q_hh[idx] + orig_off_hh[idx]
            if (
                orig_q_ho[idx] >= 3
                or (orig_q_ho[idx] >= 2 and prev_ho_dom and next_ho_dom)
                or (bar_ho >= 4 and bar_ho > bar_hh)
            ):
                for bt in range(n_beats):
                    q_fallback = bar.beat_times[bt] if bt < len(bar.beat_times) else bar.start_sec
                    off_fallback = _beat_offbeat_midpoint(bar, bt)
                    for sl, t_fallback in (
                        (_quarter_slot_list(bar, bt, tmap), q_fallback),
                        (_offbeat_slot_list(bar, bt, tmap), off_fallback),
                    ):
                        if not sl:
                            continue
                        for e in sl:
                            if e.v == "HH":
                                t_ev = e.time_sec if e.time_sec is not None else t_fallback
                                nxt = _next_cym_time(t_ev)
                                _, _, decay_ms, tail_ratio = _hihat_decay_metrics(audio["hh"], sr, t_ev, nxt)
                                sustain, _ = _compute_cymbal_sustain_and_body(y_hc, sr, t_ev, nxt)
                                if (
                                    decay_ms >= 135.0
                                    or (decay_ms >= 115.0 and tail_ratio >= 0.25)
                                    or (decay_ms >= 0.0 and sustain >= 0.50)
                                ):
                                    e.v = "HO"


def _phase_align_grid(bar_frames: list[dict], anchor_times: list[float]) -> float:
    """Shift the beat grid onto the drum attacks: median offset of kick/snare hits from their nearest beat.

    BeatThis follows the full mix and can sit a few ms off the stem-aligned onsets; a common reference
    keeps quantization margins symmetric and the synth/metronome on the recorded hits.
    """
    beats = np.array(sorted(t for bf in bar_frames if not bf["is_tacet"] for t in bf["beat_times"]))
    if len(beats) < 16 or not anchor_times:
        return 0.0
    hits = np.array(sorted(anchor_times))
    idx = np.clip(np.searchsorted(beats, hits), 1, len(beats) - 1)
    left, right = beats[idx - 1], beats[idx]
    nearest = np.where(np.abs(hits - left) <= np.abs(right - hits), left, right)
    offsets = (hits - nearest)[np.abs(hits - nearest) <= 0.035]
    if len(offsets) < max(16, int(0.2 * len(beats))):
        return 0.0
    shift = float(np.median(offsets))
    if not 0.002 <= abs(shift) <= 0.025:
        return 0.0
    for bf in bar_frames:
        bf["start_sec"] = max(0.0, bf["start_sec"] + shift)
        bf["end_sec"] = bf["end_sec"] + shift
        bf["beat_times"] = [bf["start_sec"]] + [t + shift for t in bf["beat_times"][1:]]
    return shift


def _add_hihat_foot_closes(
    bars: list[BarData],
    bar_is_offbeat: dict[int, bool],
    ev: _Evidence,
) -> None:
    """Notate the pedal closing the hi-hat on the beat after an offbeat open hi-hat (disco 'tss-k').

    These on-beat chicks are heard by ADTOF as HH but are too weak (and masked by the kick) to survive as
    stick hi-hats; dropping them hides the open/close motion, so they are written as HF instead.
    """
    if not ev.available:
        return
    cym_voices = {"HH", "HO", "HF", "RD", "RB", "CR", "CR2", "RC"}
    prev_bar: Optional[BarData] = None
    for idx, bar in enumerate(bars):
        if bar.is_tacet or len(bar.grid_16) < 16 or len(bar.beat_times) < 4:
            prev_bar = bar
            continue
        off_ho = sum(1 for s in (2, 6, 10, 14) if any(e.v == "HO" for e in bar.grid_16[s]))
        if not (bar_is_offbeat.get(idx, False) or off_ho >= 3):
            prev_bar = bar
            continue
        tuplet_beats = {tg.beat for tg in bar.tuplets}
        for s in (0, 4, 8, 12):
            beat = s // 4
            if beat in tuplet_beats or any(e.v in cym_voices for e in bar.grid_16[s]):
                continue
            if s >= 2:
                prev_slot = bar.grid_16[s - 2]
            elif prev_bar is not None and not prev_bar.is_tacet and len(prev_bar.grid_16) >= 16:
                prev_slot = prev_bar.grid_16[14]
            else:
                prev_slot = []
            if not any(e.v == "HO" for e in prev_slot):
                continue
            t_beat = bar.beat_times[beat]
            a_hh = ev.at(t_beat, "HH")
            if a_hh < HF_CLOSE_MIN_HH:
                continue
            hf = HitEvent(
                v="HF",
                vel=int(round(56 + 30 * min(1.0, a_hh))),
                time_sec=round(ev.peak_time(t_beat, "HH"), 4),
                confidence=round(min(0.9, 0.5 + 0.5 * a_hh), 3),
            )
            bar.grid_16[s] = _limit_slot_limbs(bar.grid_16[s] + [hf])
        prev_bar = bar


def _flag_contested_hits(bars, audio, raw_toms, low_toms, evidence, sr):
    """Experimental review suggestions only. Never add a limb automatically."""
    for bar in bars:
        if bar.is_tacet:
            continue
        reasons = []
        events = list(_all_bar_events(bar))
        def near(t, voices):
            return any(e.v in voices and e.time_sec is not None and abs(t-e.time_sec)<.045 for e in events)
        if trace.experimental("D03"):
            for t,pk,rms in raw_toms:
                if not bar.start_sec <= t < bar.end_sec or not near(t, ("SD","SR")):
                    continue
                if near(t,("FT","T1","T2","BD")):
                    continue
                body = _window_rms(low_toms,sr,t+.020,15,20)
                pre = _window_rms(low_toms,sr,t-.025,10,10)
                snare = _window_rms(audio["snare"],sr,t,5,28)
                if (pk >= .035 and body > 2*max(pre,.002) and rms > .3*snare
                        and evidence.available and evidence.at(t,"TT") >= .14):
                    reasons.append("鼓件衝突：小鼓與桶鼓可能同擊")
                    trace.record("stem",t,"toms","unison","review",body=body)
                    break
        if trace.experimental("D04"):
            for a,b in zip(bar.beat_times,bar.beat_times[1:]+[bar.end_sec]):
                t = (a+b)/2
                if near(t, ("CR","CR2","RC","RD","RB","HH","HO")):
                    continue
                cr = audio["crash"]
                att = _window_rms(cr,sr,t+.012,10,14)
                other = max(_window_rms(audio[k],sr,t+.012,10,14) for k in ("ride","hh"))
                if att > max(.008,1.5*other) and _cym_attack_db(cr,sr,t) >= 9:
                    reasons.append("反拍鈸起音，請比對延音")
                    trace.record("stem",t,"crash","offbeat_rise","review",rms=att)
                    break
        if reasons:
            bar.needs_review = True
            bar.review_reason = " / ".join(filter(None,[bar.review_reason,*reasons]))


def transcribe_drums(
    stems: dict[str, Path],
    bar_frames: list[dict],
    sections: list[SectionInfo],
    beats_per_bar: int = 4,
    progress_cb: Optional[Callable[[str, float], None]] = None,
    models_used_out: Optional[dict[str, str]] = None,
    clean_drums: bool = False,
    mix_audio: Optional[Path] = None,
) -> list[BarData]:
    """Detect 8+ drum/cymbal voices via ADTOF neural + DrumSep 6-stem fusion & quantization.

    ``clean_drums``: the drum stems come from an isolated drum recording instead of separating the mix.
    ``mix_audio``: the unseparated song; ADTOF on it is a second opinion for separated (non-clean) stems.
    """
    active_intervals = [
        (max(0.0, b["start_sec"] - 0.04), b["end_sec"] + 0.04)
        for b in bar_frames
        if not b["is_tacet"]
    ]

    if progress_cb:
        progress_cb("Stage 3: 正在載入 6 軌分軌並執行神經網路鼓譜辨識 (ADTOF)...", 0.15)

    # Load all 6 drum sub-stems at 44100 Hz mono
    audio: dict[str, np.ndarray] = {}
    for key in ("kick", "snare", "toms", "hh", "ride", "crash"):
        y, _ = librosa.load(str(stems[key]), sr=SR_ANALYSIS, mono=True)
        audio[key] = y.astype(np.float32)

    adtof_out = run_adtof_on_drums(stems["drums"]) if "drums" in stems else None
    adtof_hits = adtof_out.peaks if adtof_out is not None else None
    ev = _Evidence(adtof_out.act if adtof_out is not None else None)
    mix_out = run_adtof_on_mix(mix_audio) if (mix_audio is not None and not clean_drums and adtof_out is not None) else None
    ev_mix = _Evidence(mix_out.act) if mix_out is not None else None

    if models_used_out is not None:
        models_used_out["drum_transcriber"] = (
            "ADTOF-pytorch Frame_RNN + MDX23C 6-Stem Fusion"
            if adtof_hits is not None
            else "MDX23C 6-Stem DSP Fallback"
        )

    crash_is_clean, hh_p95, ride_p95, crash_p95, cym_ref_db, ride_floor_db = _compute_cymbal_reference(
        audio, SR_ANALYSIS, active_intervals
    )

    # Bandpass-filtered versions for clean onset alignment & bleed gating
    y_kick_f = _bandpass(audio["kick"], SR_ANALYSIS, 35.0, 180.0)
    y_kick_click = _bandpass(audio["kick"], SR_ANALYSIS, 1500.0, 8000.0)
    y_kick_sub = _bandpass(audio["kick"], SR_ANALYSIS, 40.0, 110.0)
    y_kick_mid = _bandpass(audio["kick"], SR_ANALYSIS, 180.0, 420.0)
    y_snare_f = _bandpass(audio["snare"], SR_ANALYSIS, 140.0, 8000.0)
    y_toms_f = _bandpass(audio["toms"], SR_ANALYSIS, 60.0, 450.0)
    y_hh_f = _bandpass(audio["hh"], SR_ANALYSIS, 2500.0, None)
    y_ride_f = _bandpass(audio["ride"], SR_ANALYSIS, 1800.0, 10000.0)
    y_crash_f = _bandpass(audio["crash"], SR_ANALYSIS, 1200.0, None)
    y_cym_f = y_hh_f + y_crash_f + y_ride_f

    raw_kick = _detect_stem_onsets(
        y_kick_f,
        audio["kick"],
        SR_ANALYSIS,
        fmin=35.0,
        fmax=220.0,
        wait_ms=55.0,
        delta_quantile=72.0,
        min_abs_peak=0.015,
        active_intervals=active_intervals,
        n_mels=12,
        peak_floor_ratio=0.14,
        env_max_ratio=0.055,
    )
    raw_kick = [(_align_kick_onset(y_kick_click, y_kick_f, SR_ANALYSIS, t), pk, rw) for t, pk, rw in raw_kick]
    raw_snare = _detect_stem_onsets(
        y_snare_f,
        audio["snare"],
        SR_ANALYSIS,
        fmin=150.0,
        fmax=8000.0,
        wait_ms=45.0,
        delta_quantile=72.0,
        min_abs_peak=0.012,
        active_intervals=active_intervals,
        n_mels=32,
        peak_floor_ratio=0.12,
        env_max_ratio=0.055,
    )
    raw_toms = _detect_stem_onsets(
        y_toms_f,
        audio["toms"],
        SR_ANALYSIS,
        fmin=60.0,
        fmax=450.0,
        wait_ms=38.0,
        delta_quantile=78.0,
        min_abs_peak=0.028,
        active_intervals=active_intervals,
        n_mels=32,
        peak_floor_ratio=0.18,
        env_max_ratio=0.08,
    )
    raw_hh = _detect_stem_onsets(
        y_hh_f,
        audio["hh"],
        SR_ANALYSIS,
        fmin=2500.0,
        fmax=16000.0,
        wait_ms=45.0,
        delta_quantile=72.0,
        min_abs_peak=0.006,
        active_intervals=active_intervals,
        n_mels=32,
        peak_floor_ratio=0.14,
        env_max_ratio=0.05,
    )
    raw_ride = _detect_stem_onsets(
        y_ride_f,
        audio["ride"],
        SR_ANALYSIS,
        fmin=1800.0,
        fmax=11000.0,
        wait_ms=55.0,
        delta_quantile=74.0,
        min_abs_peak=0.004,
        active_intervals=active_intervals,
        n_mels=32,
        peak_floor_ratio=0.22,
        env_max_ratio=0.07,
        min_local_rms_db=ride_floor_db,
    )
    raw_crash = _detect_stem_onsets(
        y_crash_f,
        audio["crash"],
        SR_ANALYSIS,
        fmin=1200.0,
        fmax=15000.0,
        wait_ms=155.0,
        delta_quantile=80.0,
        min_abs_peak=0.006,
        active_intervals=active_intervals,
        n_mels=32,
        peak_floor_ratio=0.22,
        env_max_ratio=0.08,
        min_local_rms_db=max(-60.0, cym_ref_db - 22.0),
    )

    if progress_cb:
        progress_cb("Stage 3: 正在執行跨軌串音抑制與聲部細分 (T1/T2/FT, Open HH, Ride Bell)...", 0.55)

    if trace.enabled():
        for family, values in (("kick",raw_kick),("snare",raw_snare),("toms",raw_toms),("hh",raw_hh),
                               ("ride",raw_ride),("crash",raw_crash)):
            for t,pk,rw in values:
                trace.record("stem",t,family,"onset","candidate",peak=pk,rms=rw,
                             scores={k:ev.at(t,k) for k in ev._COL} if ev.available else {})
    all_hits: list[RawHit] = []

    # 0. Crash Roll / Roll Cym (causal crescendo cymbal swells)
    rc_hits, rc_intervals, _ = _detect_cymbal_rolls(audio, bar_frames, SR_ANALYSIS)
    all_hits.extend(rc_hits)

    # 1. Snare (needed first for Kick & HH snare-bleed guards)
    snare_hits, snare_times, snare_tom_like = _fuse_snare_hits(
        audio,
        y_snare_f,
        raw_snare,
        adtof_hits["snare"] if adtof_hits is not None else None,
        active_intervals,
        ev,
        SR_ANALYSIS,
    )
    all_hits.extend(snare_hits)

    # 2. Kick
    kick_hits, kick_times = _fuse_kick_hits(
        audio,
        y_kick_f,
        y_kick_click,
        y_kick_sub,
        y_kick_mid,
        raw_kick,
        adtof_hits["kick"] if adtof_hits is not None else None,
        snare_times,
        active_intervals,
        ev,
        SR_ANALYSIS,
        ev_mix=ev_mix,
    )
    all_hits.extend(kick_hits)
    _phase_align_grid(bar_frames, kick_times + [h.time_sec for h in snare_hits if h.voice in ("SD", "SR")])

    repair_phase(bar_frames, all_hits, ev, ev_mix)
    stabilize_beats(bar_frames, ev, mix_audio)

    # 3. Toms
    tom_hits = _fuse_tom_hits(
        audio,
        y_toms_f,
        y_snare_f,
        raw_toms,
        adtof_hits["toms"] if adtof_hits is not None else None,
        kick_times,
        snare_times,
        active_intervals,
        snare_tom_like,
        ev,
        SR_ANALYSIS,
    )
    if ev_mix is not None:
        tom_hits, mix_snares = _reroute_mix_snares(tom_hits, snare_times, ev_mix)
        all_hits.extend(mix_snares)
    all_hits.extend(tom_hits)

    # 4. Cymbals (Crash, Ride, Hi-Hat)
    bar_is_offbeat = _detect_offbeat_cymbal_bars(audio, bar_frames, hh_p95, SR_ANALYSIS)
    cymbal_hits = _fuse_cymbal_hits(
        audio,
        y_hh_f,
        y_ride_f,
        y_cym_f,
        raw_hh,
        raw_ride,
        raw_crash,
        adtof_hits,
        kick_times,
        snare_times,
        bar_frames,
        bar_is_offbeat,
        rc_intervals,
        active_intervals,
        crash_is_clean,
        hh_p95,
        ride_p95,
        crash_p95,
        cym_ref_db,
        ride_floor_db,
        ev,
        SR_ANALYSIS,
        clean_drums=clean_drums,
    )
    if ev_mix is not None:
        cymbal_hits = _promote_mix_crashes(cymbal_hits, ev_mix, audio, SR_ANALYSIS)
    all_hits.extend(cymbal_hits)

    if progress_cb:
        progress_cb("Stage 3: 正在依動態節拍量化、辨識三連音並套用四肢約束...", 0.85)

    hc_p95 = max(_active_peak_p95(audio["hh"] + audio["crash"] + audio["ride"], SR_ANALYSIS, active_intervals), hh_p95, 0.01)
    bars = _quantize_bars(all_hits, bar_frames, beats_per_bar=beats_per_bar)
    _recover_wash_cymbal_beats(
        bars,
        audio,
        y_hh_f=y_hh_f,
        y_cym_f=y_cym_f,
        bar_is_offbeat=bar_is_offbeat,
        cym_ref_db=cym_ref_db,
        hc_p95=hc_p95,
        ev=ev,
        mix=ev_mix,
        sr=SR_ANALYSIS,
    )
    _smooth_cymbal_consistency(bars, audio, bar_is_offbeat=bar_is_offbeat, sr=SR_ANALYSIS)
    recover_hat_runs(bars, audio["hh"], SR_ANALYSIS, ev, ev_mix)
    _add_hihat_foot_closes(bars, bar_is_offbeat, ev)
    if trace.experimental("D03") or trace.experimental("D04"):
        _flag_contested_hits(bars, audio, raw_toms, y_toms_f, ev, SR_ANALYSIS)
    recover_masked_hits(bars, audio, y_kick_sub, y_kick_mid, ev, ev_mix, SR_ANALYSIS)
    refine_articulations(bars, audio, y_kick_click, y_kick_f, ev, ev_mix, SR_ANALYSIS)
    paired_toms(bars, audio["toms"], SR_ANALYSIS)
    hat_details(bars, audio["hh"], SR_ANALYSIS)
    adapt_triplet_grid(bars, bar_frames)
    refine_dynamics(bars, audio, ev, ev_mix, SR_ANALYSIS)
    trace.grid_snapshot(bars,"final")
    _enrich_sections(sections, bars)

    if progress_cb:
        total_toms = sum(
            1
            for b in bars
            for s in b.grid_16
            for e in s
            if e.v in ("T1", "T2", "FT")
        ) + sum(
            1
            for b in bars
            for tg in b.tuplets
            for s in tg.hits
            for e in s
            if e.v in ("T1", "T2", "FT")
        )
        progress_cb(f"Stage 3 完成：已完成 {len(bars)} 小節採譜（共 {total_toms} 顆桶鼓事件）", 1.0)
    return bars
