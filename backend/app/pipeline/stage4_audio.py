"""Stage 4: Acoustic drum kit synthesis, 0-drift GM MIDI, and comparison MP3 exports."""

from __future__ import annotations

import bisect
import io
import logging
import math
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional

import mido
import numpy as np
import scipy.signal
import soundfile as sf

from app.models.score import VOICE_CODES, HitEvent, ScoreDocument

logger = logging.getLogger(__name__)

SR_OUT = 44100
ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
DEFAULT_KIT_DIR = ASSETS_DIR / "drum_kit"
AVL_SAMPLES_DIR = ASSETS_DIR / "avl_drumkits" / "Samples"
DEFAULT_DRUM_KIT = "black_pearl"

DRUM_KIT_CATALOG: tuple[dict[str, object], ...] = (
    {
        "id": "black_pearl",
        "name": "Pearl 錄音室搖滾",
        "subtitle": 'Pearl 22" / Sabian AA·AAX（均衡百搭）',
        "midi_program": 0,
    },
    {
        "id": "red_zeppelin",
        "name": "Ludwig 重搖滾",
        "subtitle": 'Ludwig 26" / Pork Pie / Zildjian A·K（厚實猛烈）',
        "midi_program": 16,
    },
    {
        "id": "pop_bright",
        "name": "Pearl 清脆流行",
        "subtitle": "亮小鼓 / 收斂延音（Disco / Pop 清晰）",
        "midi_program": 8,
    },
)
DRUM_KIT_BY_ID: dict[str, dict[str, object]] = {str(item["id"]): item for item in DRUM_KIT_CATALOG}

AVL_KIT_MAPS: dict[str, dict[str, str]] = {
    "black_pearl": {
        "BD": "36-Pearl22Kick",
        "SD": "38-PearlSnare2",
        "SR": "40-PearlSnare2Edge",
        "SG": "38-PearlSnare2",
        "T1": "45-Pearl12Tom",
        "T2": "47-Pearl13Tom2",
        "FT": "41-Pearl16FloorTom",
        "HH": "42-SabianRockHatClosed",
        "HO": "46-SabianRockHatSemiOpen",
        "HF": "44-SabianRockHatPedal",
        "RD": "51-SabianAAX20Ride",
        "RB": "53-SabianAAX20RideBell",
        "CR": "49-SabianAA16Crash",
        "CR2": "57-SabianAAX17Crash",
    },
    "red_zeppelin": {
        "BD": "36-Ludwig26Kick",
        "SD": "38-PorkpieSnare",
        "SR": "40-PorkpieSnareEdge",
        "SG": "38-PorkpieSnare",
        "T1": "45-Ludwig14Tom",
        "T2": "41-Ludwig16FloorTom",
        "FT": "43-Ludwig18FloorTom",
        "HH": "42-SabianRockHatClosed",
        "HO": "46-SabianRockHatSemiOpen",
        "HF": "44-SabianRockHatPedal",
        "RD": "51-ZildjianA24Ride",
        "RB": "53-ZildjianA24RideBell",
        "CR": "49-ZildjianA20Crash",
        "CR2": "57-ZildjianK17Crash",
    },
    "pop_bright": {
        "BD": "36-Pearl22Kick",
        "SD": "38-PearlSnare",
        "SR": "40-PearlSnareEdge",
        "SG": "38-PearlSnare",
        "T1": "45-Pearl12Tom",
        "T2": "47-Pearl13Tom2",
        "FT": "41-Pearl16FloorTom",
        "HH": "42-SabianRockHatClosed",
        "HO": "46-SabianRockHatSemiOpen",
        "HF": "44-SabianRockHatPedal",
        "RD": "51-SabianAAX20Ride",
        "RB": "53-SabianAAX20RideBell",
        "CR": "49-SabianAA16Crash",
        "CR2": "57-SabianAAX17Crash",
    },
}

VOICE_MIX_GAIN: dict[str, float] = {
    "BD": 1.08,
    "SD": 1.18,
    "SR": 1.18,
    "SG": 0.65,
    "T1": 1.02,
    "T2": 1.02,
    "FT": 1.08,
    "HH": 0.74,
    "HS": 0.75,
    "HO": 0.78,
    "HF": 0.68,
    "RD": 0.80,
    "RB": 0.86,
    "CR": 0.82,
    "CR2": 0.82,
    "RC": 0.85,
}

_KIT_SAMPLE_CACHE: dict[tuple[str, str], tuple[dict[str, list[np.ndarray]], bool]] = {}


def list_drum_kits() -> list[dict[str, str]]:
    """Return user-selectable acoustic drum kit options."""
    return [
        {"id": str(k["id"]), "name": str(k["name"]), "subtitle": str(k["subtitle"])}
        for k in DRUM_KIT_CATALOG
    ]


def is_valid_drum_kit(kit_id: str) -> bool:
    return kit_id in DRUM_KIT_BY_ID


def normalize_drum_kit(kit_id: Optional[str]) -> str:
    if kit_id and kit_id in DRUM_KIT_BY_ID:
        return kit_id
    return DEFAULT_DRUM_KIT

GM_DRUM_MAP: dict[str, int] = {
    "BD": 36,
    "SD": 38,
    "SR": 40,
    "SG": 38,
    "HH": 42,
    "HF": 44,
    "HS": 46,  # GM has no dedicated half-open key.
    "HO": 46,
    "FT": 43,
    "T2": 47,
    "T1": 48,
    "CR": 49,
    "CR2": 57,
    "RC": 49,
    "RD": 51,
    "RB": 53,
}

VOICE_PAN: dict[str, float] = {
    "BD": 0.0,
    "SD": -0.05,
    "SR": -0.05,
    "SG": -0.05,
    "HH": -0.36,
    "HS": -0.36,
    "HO": -0.36,
    "HF": -0.36,
    "T1": -0.22,
    "T2": 0.12,
    "FT": 0.36,
    "RD": 0.42,
    "RB": 0.42,
    "CR": -0.45,
    "CR2": 0.45,
    "RC": -0.25,
}


def _butter_filter(arr: np.ndarray, sr: int, low: Optional[float], high: Optional[float]) -> np.ndarray:
    nyq = 0.5 * sr
    if low and high:
        sos = scipy.signal.butter(3, [low / nyq, min(high / nyq, 0.97)], btype="bandpass", output="sos")
    elif low:
        sos = scipy.signal.butter(3, low / nyq, btype="highpass", output="sos")
    elif high:
        sos = scipy.signal.butter(3, min(high / nyq, 0.97), btype="lowpass", output="sos")
    else:
        return arr
    return scipy.signal.sosfilt(sos, arr).astype(np.float32)


def _synth_membrane(
    dur_sec: float,
    f_start: float,
    f_end: float,
    decay_sec: float,
    click_gain: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n = int(dur_sec * SR_OUT)
    t = np.arange(n, dtype=np.float64) / SR_OUT
    freq = f_end + (f_start - f_end) * np.exp(-t / 0.022)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR_OUT
    body = np.sin(phase) * np.exp(-t / decay_sec)
    # 2nd harmonic warmth
    body += 0.28 * np.sin(1.58 * phase) * np.exp(-t / (decay_sec * 0.55))
    click = _butter_filter(rng.standard_normal(n).astype(np.float32), SR_OUT, 1800.0, 7500.0)
    click *= np.exp(-t / 0.005) * click_gain
    env_att = np.minimum(1.0, t / 0.0012)
    sig = (body + click) * env_att
    pk = float(np.max(np.abs(sig))) + 1e-8
    return (sig / pk * 0.88).astype(np.float32)


def _synth_snare(
    dur_sec: float,
    shell_hz: float,
    wire_gain: float,
    decay_sec: float,
    rim_hz: Optional[float],
    rng: np.random.Generator,
) -> np.ndarray:
    n = int(dur_sec * SR_OUT)
    t = np.arange(n, dtype=np.float64) / SR_OUT
    freq = shell_hz * (1.0 + 0.35 * np.exp(-t / 0.015))
    phase = 2.0 * np.pi * np.cumsum(freq) / SR_OUT
    shell = 0.65 * np.sin(phase) * np.exp(-t / (decay_sec * 0.65))
    wires = _butter_filter(rng.standard_normal(n).astype(np.float32), SR_OUT, 1100.0, 8800.0)
    wires *= np.exp(-t / decay_sec) * wire_gain
    sig = shell + wires
    if rim_hz:
        sig += 0.45 * np.sin(2.0 * np.pi * rim_hz * t) * np.exp(-t / 0.065)
    sig *= np.minimum(1.0, t / 0.0008)
    pk = float(np.max(np.abs(sig))) + 1e-8
    return (sig / pk * 0.88).astype(np.float32)


def _synth_cymbal(
    dur_sec: float,
    low_hz: float,
    high_hz: float,
    decay_sec: float,
    partials: list[float],
    partial_gain: float,
    rng: np.random.Generator,
) -> np.ndarray:
    n = int(dur_sec * SR_OUT)
    t = np.arange(n, dtype=np.float64) / SR_OUT
    noise = _butter_filter(rng.standard_normal(n).astype(np.float32), SR_OUT, low_hz, high_hz)
    shimmer = noise * np.exp(-t / decay_sec)
    metal = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate(partials):
        metal += np.sin(2.0 * np.pi * f * t + idx * 0.7) * np.exp(-t / (decay_sec * (0.9 - 0.08 * idx)))
    metal *= partial_gain / max(len(partials), 1)
    # Initial stick attack
    stick = _butter_filter(rng.standard_normal(n).astype(np.float32), SR_OUT, 3500.0, 12000.0)
    stick *= np.exp(-t / 0.006) * 0.65
    sig = (shimmer + metal + stick) * np.minimum(1.0, t / 0.001)
    pk = float(np.max(np.abs(sig))) + 1e-8
    return (sig / pk * 0.82).astype(np.float32)


def _synth_cymbal_roll(dur_sec: float, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a crescendo mallet-roll crash cymbal swell (Roll Cym)."""
    n = int(dur_sec * SR_OUT)
    t = np.arange(n, dtype=np.float64) / SR_OUT
    peak_t = dur_sec * 0.85

    wash = _butter_filter(rng.standard_normal(n).astype(np.float32), SR_OUT, 2000.0, 14000.0)
    metal = np.zeros(n, dtype=np.float64)
    for idx, f in enumerate((2150.0, 3380.0, 4950.0, 7120.0)):
        metal += np.sin(2.0 * np.pi * f * t + idx * 0.9)
    metal *= 0.12

    # Soft mallet roll amplitude modulation
    mallet_mod = 0.78 + 0.22 * np.abs(np.sin(2.0 * np.pi * 16.0 * t))
    env = np.where(
        t <= peak_t,
        (t / max(peak_t, 1e-4)) ** 2.2,
        np.exp(-(t - peak_t) / 0.07),
    )
    sig = (wash + metal) * env * mallet_mod
    pk = float(np.max(np.abs(sig))) + 1e-8
    return (sig / pk * 0.78).astype(np.float32)


def _to_stereo(mono: np.ndarray, spread_delay_samples: int = 0) -> np.ndarray:
    if spread_delay_samples <= 0:
        return np.stack([mono, mono], axis=1)
    right = np.concatenate([np.zeros(spread_delay_samples, dtype=np.float32), mono[:-spread_delay_samples]])
    return np.stack([mono, right], axis=1)


def ensure_drum_kit(kit_dir: Path = DEFAULT_KIT_DIR) -> dict[str, Path]:
    """Ensure all 14 acoustic drum voice WAV samples exist (synthesizing missing ones)."""
    kit_dir = Path(kit_dir)
    kit_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261209)

    generators: dict[str, Callable[[], np.ndarray]] = {
        "BD": lambda: _to_stereo(_synth_membrane(0.32, 130.0, 48.0, 0.095, 0.45, rng)),
        "SD": lambda: _to_stereo(_synth_snare(0.28, 188.0, 1.15, 0.085, None, rng), 4),
        "SR": lambda: _to_stereo(_synth_snare(0.32, 195.0, 1.35, 0.095, 490.0, rng), 5),
        "SG": lambda: _to_stereo(_synth_snare(0.14, 180.0, 0.75, 0.045, None, rng) * 0.65),
        "T1": lambda: _to_stereo(_synth_membrane(0.36, 215.0, 165.0, 0.12, 0.28, rng)),
        "T2": lambda: _to_stereo(_synth_membrane(0.42, 152.0, 118.0, 0.14, 0.25, rng)),
        "FT": lambda: _to_stereo(_synth_membrane(0.52, 98.0, 72.0, 0.18, 0.24, rng)),
        "HH": lambda: _to_stereo(_synth_cymbal(0.11, 5200.0, 15000.0, 0.026, [6400.0, 8700.0], 0.25, rng)),
        "HS": lambda: _to_stereo(_synth_cymbal(0.29, 3600.0, 14500.0, 0.10, [4200.0, 6100.0], 0.27, rng), 7),
        "HO": lambda: _to_stereo(_synth_cymbal(0.65, 3600.0, 14500.0, 0.19, [4200.0, 6100.0, 8900.0], 0.30, rng), 7),
        "HF": lambda: _to_stereo(_synth_cymbal(0.08, 2200.0, 7200.0, 0.020, [3100.0], 0.20, rng)),
        "RD": lambda: _to_stereo(_synth_cymbal(0.85, 2600.0, 13000.0, 0.26, [2850.0, 4120.0, 5890.0], 0.45, rng), 8),
        "RB": lambda: _to_stereo(_synth_cymbal(0.75, 2200.0, 11000.0, 0.22, [1480.0, 2340.0, 3580.0, 5120.0], 1.25, rng), 4),
        "CR": lambda: _to_stereo(_synth_cymbal(1.65, 2100.0, 15500.0, 0.48, [2450.0, 3680.0, 5310.0], 0.28, rng), 14),
        "CR2": lambda: _to_stereo(_synth_cymbal(1.75, 1900.0, 14500.0, 0.52, [2180.0, 3290.0, 4880.0], 0.28, rng), 18),
        "RC": lambda: _to_stereo(_synth_cymbal_roll(0.85, rng), 10),
    }

    paths: dict[str, Path] = {}
    for code in VOICE_CODES:
        wav_path = kit_dir / f"{code}.wav"
        if not wav_path.exists() or wav_path.stat().st_size < 512:
            audio = generators[code]()
            sf.write(str(wav_path), audio, SR_OUT, subtype="PCM_16")
        paths[code] = wav_path
    return paths


def _trim_leading_silence(stereo: np.ndarray, sr: int) -> np.ndarray:
    """Trim dead pre-roll silence so stick transients align within 1ms of timestamps."""
    env = np.max(np.abs(stereo), axis=1)
    pk = float(np.max(env)) if env.size else 0.0
    if pk <= 1e-6:
        return stereo
    thresh = max(0.0025, 0.015 * pk)
    above = np.flatnonzero(env >= thresh)
    if len(above) == 0:
        return stereo
    first_idx = int(above[0])
    back_samples = min(first_idx, int(0.001 * sr))
    start_idx = first_idx - back_samples
    trimmed = stereo[start_idx:].copy()
    fade_in = min(int(0.0005 * sr), len(trimmed))
    if fade_in > 1:
        trimmed[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)[:, None]
    return trimmed


def _apply_decay_taper(stereo: np.ndarray, hold_sec: float, fade_sec: float, sr: int) -> np.ndarray:
    hold_n = int(hold_sec * sr)
    fade_n = max(1, int(fade_sec * sr))
    if len(stereo) <= hold_n:
        return stereo
    out = stereo[: min(len(stereo), hold_n + fade_n + int(0.02 * sr))].copy()
    end_fade = min(len(out), hold_n + fade_n)
    taper = np.linspace(1.0, 0.02, end_fade - hold_n, dtype=np.float32)[:, None]
    out[hold_n:end_fade] *= taper
    if len(out) > end_fade:
        tail_t = np.linspace(0.02, 0.0, len(out) - end_fade, dtype=np.float32)[:, None]
        out[end_fade:] *= tail_t
    return out


def _build_acoustic_crash_roll_layers(cr_layers: list[np.ndarray], sr: int) -> list[np.ndarray]:
    """Synthesize a real acoustic crescendo crash roll from studio Crash layers."""
    roll_dur = 0.85
    tail_dur = 0.30
    total_n = int((roll_dur + tail_dur) * sr)
    buf = np.zeros((total_n, 2), dtype=np.float32)

    n_taps = 10
    tap_times = np.linspace(0.0, 0.80, n_taps)
    fade_in_n = max(1, int(0.022 * sr))
    for k, t_off in enumerate(tap_times):
        src = cr_layers[min(len(cr_layers) - 1, (k * len(cr_layers)) // n_taps)].copy()
        if len(src) > fade_in_n:
            src[:fade_in_n] *= np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)[:, None]
        w = float(0.12 + 0.88 * ((k / max(1, n_taps - 1)) ** 1.8))
        st = int(round(float(t_off) * sr))
        en = min(total_n, st + len(src))
        if en > st:
            buf[st:en] += src[: en - st] * w

    rel_i = int(roll_dur * sr)
    if len(buf) > rel_i:
        t_rel = np.arange(len(buf) - rel_i, dtype=np.float32) / sr
        env = np.exp(-t_rel / 0.09)[:, None]
        buf[rel_i:] *= env
    pk = float(np.max(np.abs(buf))) + 1e-8
    base = (buf / pk * 0.78).astype(np.float32)
    return [(base * scale).astype(np.float32) for scale in (0.65, 0.78, 0.88, 0.95, 1.0)]


def _load_kit_layers(
    drum_kit: str,
    kit_dir: Path = DEFAULT_KIT_DIR,
) -> tuple[dict[str, list[np.ndarray]], bool]:
    """Load 5-velocity AVL studio FLAC layers (with cached fallback to synthetic WAVs)."""
    kit_id = normalize_drum_kit(drum_kit)
    cache_key = (kit_id, str(Path(kit_dir).resolve()))
    cached = _KIT_SAMPLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    kit_map = AVL_KIT_MAPS[kit_id]
    use_avl = AVL_SAMPLES_DIR.exists() and all(
        (AVL_SAMPLES_DIR / f"{prefix}-5.flac").exists() for prefix in kit_map.values()
    )

    if use_avl:
        layers_by_voice: dict[str, list[np.ndarray]] = {}
        for voice, prefix in kit_map.items():
            v_layers: list[np.ndarray] = []
            for lvl in range(1, 6):
                p = AVL_SAMPLES_DIR / f"{prefix}-{lvl}.flac"
                data, sr = sf.read(str(p), dtype="float32", always_2d=True)
                if sr != SR_OUT:
                    g = math.gcd(SR_OUT, sr)
                    data = scipy.signal.resample_poly(data, SR_OUT // g, sr // g, axis=0).astype(np.float32)
                if data.shape[1] == 1:
                    data = np.repeat(data, 2, axis=1)
                data = _trim_leading_silence(data, SR_OUT)

                if kit_id == "pop_bright":
                    if voice in ("SD", "SR"):
                        hi0 = _butter_filter(data[:, 0], SR_OUT, 3500.0, None)
                        boosted = data[:, 0] + 0.33 * hi0
                        pk_b = float(np.max(np.abs(boosted)))
                        if pk_b > 0.96:
                            boosted *= 0.96 / pk_b
                        data = np.stack([boosted, boosted], axis=1).astype(np.float32)
                    elif voice == "HO":
                        data = _apply_decay_taper(data, 0.34, 0.16, SR_OUT)
                    elif voice in ("CR", "CR2"):
                        data = _apply_decay_taper(data, 1.05, 0.45, SR_OUT)
                    elif voice == "FT":
                        data = _apply_decay_taper(data, 0.38, 0.20, SR_OUT)

                v_layers.append(data)
            layers_by_voice[voice] = v_layers

        layers_by_voice["HS"] = [_apply_decay_taper(x.copy(), .18, .09, SR_OUT) for x in layers_by_voice["HO"]]
        layers_by_voice["RC"] = _build_acoustic_crash_roll_layers(layers_by_voice["CR"], SR_OUT)
        res = (layers_by_voice, True)
        _KIT_SAMPLE_CACHE[cache_key] = res
        return res

    # Fallback: legacy single-layer WAV samples
    kit_paths = ensure_drum_kit(kit_dir)
    fallback_layers: dict[str, list[np.ndarray]] = {}
    for code, p in kit_paths.items():
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        fallback_layers[code] = [data]
    res = (fallback_layers, False)
    _KIT_SAMPLE_CACHE[cache_key] = res
    return res


def timeline_origin(score: ScoreDocument, origin: str = "song") -> float:
    if origin not in {"song", "bar"}:
        raise ValueError("origin must be song or bar")
    return score.bars[0].start_sec if origin == "bar" and score.bars else 0.0


def _collect_timed_events(score: ScoreDocument, origin: str = "song") -> list[tuple[float, HitEvent]]:
    """Convert quantized grid_16 and tuplets into exact audio timestamps following tempo curve."""
    zero = timeline_origin(score, origin)
    events: list[tuple[float, HitEvent]] = []
    for bar in score.bars:
        if bar.is_tacet:
            continue
        bts = list(bar.beat_times) + [bar.end_sec]
        n_beats = len(bar.beat_times)

        def _beat_frac_to_sec(beat_idx: int, frac: float) -> float:
            b = min(max(beat_idx, 0), n_beats - 1)
            t0, t1 = bts[b], bts[b + 1]
            return t0 + frac * (t1 - t0)

        for slot_idx, slot_hits in enumerate(bar.grid_16):
            if not slot_hits:
                continue
            b = slot_idx // 4
            frac = (slot_idx % 4) / 4.0
            t = _beat_frac_to_sec(b, frac)
            for ev in slot_hits:
                events.append((t - zero, ev))

        for tg in bar.tuplets:
            for k, slot_hits in enumerate(tg.hits):
                if not slot_hits:
                    continue
                t = _beat_frac_to_sec(tg.beat, k / tg.division)
                for ev in slot_hits:
                    events.append((t - zero, ev))

    events.sort(key=lambda pair: pair[0])
    return events


def _render_drums_wav(
    score: ScoreDocument,
    out_wav: Path,
    drum_kit: str = DEFAULT_DRUM_KIT,
    kit_dir: Path = DEFAULT_KIT_DIR,
) -> None:
    """Render sample-accurate, 0-drift multi-velocity stereo studio drums WAV with choke groups."""
    layers_by_voice, is_multivelocity = _load_kit_layers(drum_kit, kit_dir)
    layer_rms: dict[str, list[float]] = {
        code: [float(np.sqrt(np.mean(arr ** 2))) + 1e-6 for arr in v_list]
        for code, v_list in layers_by_voice.items()
    }

    events = _collect_timed_events(score)
    total_samples = int(np.ceil((score.meta.duration_sec + 1.0) * SR_OUT))
    buf = np.zeros((total_samples, 2), dtype=np.float32)

    # Precompute timestamps for Open Hi-Hat choke on HH/HF and soft self-choke on consecutive HO
    choke_times = [t for t, ev in events if ev.v in ("HH", "HF")]
    ho_times = [t for t, ev in events if ev.v in ("HO", "HS")]
    choke_idx = 0
    ho_idx = 0

    last_hit_time: dict[str, float] = {}
    alt_toggle: dict[str, bool] = {}

    for t, ev in events:
        v_layers = layers_by_voice.get(ev.v)
        if not v_layers:
            continue
        start_i = int(round(t * SR_OUT))
        if start_i < 0 or start_i >= total_samples:
            continue

        rms_comp = 1.0
        if len(v_layers) > 1:
            if ev.v == "SG":
                base_idx = 0 if ev.vel <= 34 else 1
            elif ev.vel <= 32:
                base_idx = 0
            elif ev.vel <= 58:
                base_idx = 1
            elif ev.vel <= 84:
                base_idx = 2
            elif ev.vel <= 106:
                base_idx = 3
            else:
                base_idx = 4
            base_idx = min(base_idx, len(v_layers) - 1)
            layer_idx = base_idx
            prev_t = last_hit_time.get(ev.v, -10.0)
            if (t - prev_t) < 0.24:
                alt_on = alt_toggle.get(ev.v, False)
                alt_toggle[ev.v] = not alt_on
                if alt_on:
                    layer_idx = base_idx - 1 if base_idx > 0 else min(1, len(v_layers) - 1)
            else:
                alt_toggle[ev.v] = True
            last_hit_time[ev.v] = t
            smp = v_layers[layer_idx]
            if layer_idx != base_idx:
                v_rms = layer_rms[ev.v]
                rms_comp = min(1.25, v_rms[base_idx] / max(v_rms[layer_idx], 1e-6))
        else:
            smp = v_layers[0]

        mix_gain = VOICE_MIX_GAIN.get(ev.v, 1.0)
        if is_multivelocity:
            vel_gain = 0.72 + 0.28 * (ev.vel / 127.0)
        else:
            vel_gain = (ev.vel / 127.0) ** 1.25
        gain = vel_gain * mix_gain * rms_comp

        pan = VOICE_PAN.get(ev.v, 0.0)
        # Equal-power pan scaling
        ang = (pan + 1.0) * 0.25 * np.pi
        g_l = gain * float(np.cos(ang)) * 1.414
        g_r = gain * float(np.sin(ang)) * 1.414

        chunk = smp
        if ev.v in ("HO", "HS"):
            while choke_idx < len(choke_times) and choke_times[choke_idx] <= t + 0.010:
                choke_idx += 1
            while ho_idx < len(ho_times) and ho_times[ho_idx] <= t + 0.010:
                ho_idx += 1

            cut_spec: Optional[tuple[int, int]] = None
            if choke_idx < len(choke_times):
                csamp = int((choke_times[choke_idx] - t) * SR_OUT)
                if 0 < csamp < len(smp):
                    cut_spec = (csamp, int(0.015 * SR_OUT))
            if ho_idx < len(ho_times):
                hsamp = int((ho_times[ho_idx] - t) * SR_OUT)
                if 0 < hsamp < len(smp) and (cut_spec is None or hsamp < cut_spec[0]):
                    cut_spec = (hsamp, int(0.025 * SR_OUT))

            if cut_spec is not None:
                choke_samp, fade_len = cut_spec
                end_cut = min(len(smp), choke_samp + fade_len)
                chunk = smp[:end_cut].copy()
                fade = np.linspace(1.0, 0.0, end_cut - choke_samp, dtype=np.float32)[:, None]
                chunk[choke_samp:] *= fade

        end_i = min(total_samples, start_i + len(chunk))
        copy_len = end_i - start_i
        buf[start_i:end_i, 0] += chunk[:copy_len, 0] * g_l
        buf[start_i:end_i, 1] += chunk[:copy_len, 1] * g_r

    # Trim strictly to exact score duration for clean sync
    exact_len = int(round(score.meta.duration_sec * SR_OUT))
    buf = buf[:exact_len]

    # Subtle stereo early-reflection studio room glue (<= 26ms so 32nd notes stay tight)
    n_buf = len(buf)
    if is_multivelocity and n_buf > int(0.05 * SR_OUT):
        d11 = int(0.011 * SR_OUT)
        d17 = int(0.017 * SR_OUT)
        d26 = int(0.026 * SR_OUT)
        mono_sum = 0.5 * (buf[:, 0] + buf[:, 1])
        lp_room = _butter_filter(mono_sum, SR_OUT, None, 5500.0)
        room = np.zeros_like(buf)
        room[d11:, 1] += buf[:-d11, 0] * 0.075
        room[d17:, 0] += buf[:-d17, 1] * 0.065
        room[d26:, 0] += lp_room[:-d26] * 0.055
        room[d26:, 1] += lp_room[:-d26] * 0.055
        buf = buf + room

        # Calibrate active drum bus loudness toward -15.5 dBFS
        step_50ms = max(1, int(0.050 * SR_OUT))
        sq = 0.5 * (buf[:, 0] ** 2 + buf[:, 1] ** 2)
        n_blocks = n_buf // step_50ms
        if n_blocks > 0:
            block_means = sq[: n_blocks * step_50ms].reshape(n_blocks, step_50ms).mean(axis=1)
            active_thr = 10.0 ** (-45.0 / 10.0)
            active_blocks = block_means[block_means >= active_thr]
            if active_blocks.size > 0:
                active_rms = float(np.sqrt(np.mean(active_blocks)))
                target_rms = 10.0 ** (-15.5 / 20.0)
                cal_gain = float(np.clip(target_rms / max(active_rms, 1e-6), 0.55, 2.2))
                buf *= cal_gain

    peak = float(np.max(np.abs(buf))) if buf.size else 0.0
    if peak > 0.94:
        buf = np.tanh(buf * (0.90 / peak) * 1.15) / 1.15 * 0.96

    sf.write(str(out_wav), buf, SR_OUT, subtype="PCM_16")


def midi_bytes(score: ScoreDocument, origin: str = "song", drum_kit: Optional[str] = None) -> bytes:
    """Type 0, GM 10. Anchor every beat to the same seconds as the synth."""
    zero = timeline_origin(score, origin)
    tpb = 960
    mid = mido.MidiFile(type=0, ticks_per_beat=tpb)
    track = mid.add_track()
    num, den = map(int, score.meta.time_signature.split("/"))
    track.append(mido.MetaMessage("time_signature", numerator=num, denominator=den))
    kit = DRUM_KIT_BY_ID[normalize_drum_kit(drum_kit or score.meta.drum_kit)]
    track.append(mido.Message("program_change", channel=9, program=int(kit["midi_program"])))
    events = []
    anchors = []
    ticks = []
    tempos = []
    cursor = 0
    elapsed = 0.0

    def interval(start, end, length):
        nonlocal cursor, elapsed
        if end <= start or length <= 0:
            raise ValueError("Non-monotonic beat map")
        # Compensate previous microsecond rounding at the next anchor.
        tempo = round((end - zero - elapsed) * 1e6 * tpb / length)
        if not 1 <= tempo <= 0xffffff:
            raise ValueError("Tempo outside MIDI range")
        anchors.append(start - zero)
        ticks.append(cursor)
        tempos.append(tempo)
        events.append((cursor, 0, mido.MetaMessage("set_tempo", tempo=tempo)))
        elapsed += length * tempo / (tpb * 1e6)
        cursor += length

    last = zero
    for bar in score.bars:
        times = [*bar.beat_times, bar.end_sec]
        if not bar.beat_times or times[0] < last - 1e-5:
            raise ValueError("Missing or overlapping beat times")
        if times[0] > last + 1e-5:
            # Preserve pickups and gaps exactly without adding them twice.
            gap = times[0] - last
            interval(last, times[0], max(1, round(gap * tpb / 0.5)))
        for beat, (a, b) in enumerate(zip(times, times[1:]), 1):
            if bar.tempo_mark and beat == bar.tempo_mark.beat:
                from app.pipeline.tempo import label
                text = label(bar.tempo_mark).replace("→", "->")
                events.append((cursor, 0, mido.MetaMessage("marker", text=text)))
            interval(a, b, round(tpb * 4 / den))
        last = bar.end_sec

    for t, hit in _collect_timed_events(score, origin):
        i = max(0, bisect.bisect_right(anchors, t) - 1)
        start = ticks[i] + round((t - anchors[i]) * tpb * 1e6 / tempos[i])
        note = GM_DRUM_MAP.get(hit.v, 38)
        count = 8 if hit.v == "RC" else 1
        for j in range(count):
            tick = start + j * (tpb // 8)
            velocity = min(hit.vel, 48) if hit.v == "SG" else hit.vel
            if count > 1:
                lo, hi = max(28, velocity - 55), min(120, velocity + 10)
                velocity = round(lo + (hi - lo) * j / 7)
            events.append((tick, 2, mido.Message("note_on", channel=9, note=note, velocity=velocity)))
            events.append((tick + tpb // 12, 1, mido.Message("note_off", channel=9, note=note, velocity=0)))
    end = max(cursor, max((tick for tick, _, _ in events), default=0))
    events.append((end, 3, mido.MetaMessage("end_of_track")))
    prev = 0
    for tick, _, msg in sorted(events, key=lambda e: e[:2]):
        track.append(msg.copy(time=tick - prev))
        prev = tick
    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()


def _export_midi(score: ScoreDocument, out_mid: Path, drum_kit: str = DEFAULT_DRUM_KIT,
                 origin: str = "song") -> None:
    out_mid.write_bytes(midi_bytes(score, origin, drum_kit))


def _run_ffmpeg_mix(cmd: list[str]) -> None:
    if cmd and cmd[0] == "ffmpeg":
        cmd = [shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg", *cmd[1:]]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {' '.join(cmd)}\n{proc.stderr}")


def export_audio_and_midi(
    score: ScoreDocument,
    source_audio: Path,
    stems: dict[str, Path],
    exports_dir: Path,
    kit_dir: Path = DEFAULT_KIT_DIR,
    drum_kit: Optional[str] = None,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> dict[str, Path]:
    """Generate drums_synth.wav, drums.mid, compare_mix.mp3, and backing_plus_drums.mp3."""
    exports_dir = Path(exports_dir)
    exports_dir.mkdir(parents=True, exist_ok=True)
    kit_id = normalize_drum_kit(drum_kit or getattr(score.meta, "drum_kit", None))

    if progress_cb:
        kit_name = DRUM_KIT_BY_ID[kit_id]["name"]
        progress_cb(f"Stage 4: 正在載入「{kit_name}」真實鼓組取樣並合成 0 漂移音軌...", 0.2)

    drums_synth_wav = exports_dir / "drums_synth.wav"
    _render_drums_wav(score, drums_synth_wav, drum_kit=kit_id, kit_dir=kit_dir)

    if progress_cb:
        progress_cb("Stage 4: 正在匯出動態 Tempo Map GM MIDI...", 0.5)

    drums_mid = exports_dir / "drums.mid"
    _export_midi(score, drums_mid, drum_kit=kit_id)

    if progress_cb:
        progress_cb("Stage 4: 正在混音「左原曲/右採譜」與「無鼓伴奏+採譜鼓」對照 MP3...", 0.75)

    compare_mp3 = exports_dir / "compare_mix.mp3"
    _run_ffmpeg_mix(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source_audio),
            "-i",
            str(drums_synth_wav),
            "-filter_complex",
            "[0:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1,volume=-3dB[l];"
            "[1:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1[r];"
            "[l][r]join=inputs=2:channel_layout=stereo[out]",
            "-map",
            "[out]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(compare_mp3),
        ]
    )

    backing_plus_mp3 = exports_dir / "backing_plus_drums.mp3"
    _run_ffmpeg_mix(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(stems["no_drums"]),
            "-i",
            str(drums_synth_wav),
            "-filter_complex",
            "[0:a]volume=-1dB[bg];[bg][1:a]amix=inputs=2:duration=longest:normalize=0[out]",
            "-map",
            "[out]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(backing_plus_mp3),
        ]
    )

    drums_ab_mp3 = exports_dir / "drums_ab.mp3"
    _run_ffmpeg_mix(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(stems["drums"]),
            "-i",
            str(drums_synth_wav),
            "-filter_complex",
            "[0:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1,volume=-1dB[l];"
            "[1:a]aformat=channel_layouts=stereo,pan=mono|c0=0.5*c0+0.5*c1[r];"
            "[l][r]join=inputs=2:channel_layout=stereo[out]",
            "-map",
            "[out]",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(drums_ab_mp3),
        ]
    )

    stream_synth_mp3 = exports_dir / "stream_synth.mp3"
    _run_ffmpeg_mix(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(drums_synth_wav),
            "-c:a",
            "libmp3lame",
            "-b:a",
            "160k",
            str(stream_synth_mp3),
        ]
    )

    if progress_cb:
        progress_cb("Stage 4 完成：已產出 MIDI、對照試聽 MP3 與伴奏疊合 MP3", 1.0)

    return {
        "drums_synth_wav": drums_synth_wav,
        "midi": drums_mid,
        "compare_mp3": compare_mp3,
        "backing_plus_mp3": backing_plus_mp3,
        "drums_ab_mp3": drums_ab_mp3,
    }
