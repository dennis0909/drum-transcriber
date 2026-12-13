"""Parse Songsterr MIDI drum tracks and align them to our audio without using any transcription model.

Alignment uses kick/snare onsets picked from 2 ms RMS envelopes of the DrumSep kick/snare stems (not ADTOF, not
librosa onset_strength): a global offset (+ scale) maximizing matched reference kicks/snares within 30 ms, then 10 s
windows refine a smoothed piecewise-linear warp. Writes out/<song>/hits_REF.csv and out/reference_alignment.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from scipy.signal import butter, medfilt, sosfiltfilt

from bench_common import OUT, SONGS, match, write_hits

HERE = Path(__file__).resolve().parent
REFS = {
    "link-song-b6bbf3": HERE / "reference_tabs/hue-sick-love-song/hue-爛情歌 - Sick Love Song-11-09-2026.mid",
    "link-song": HERE / "reference_tabs/slash-nothing-to-say/Slash-Nothing to Say (Right version)-05-14-2025.mid",
}
PITCH = {
    35: ("kick", "BD"), 36: ("kick", "BD"),
    37: ("snare", "SR"), 38: ("snare", "SD"), 40: ("snare", "SD"),
    41: ("tom", "FT"), 43: ("tom", "FT"), 45: ("tom", "T2"), 47: ("tom", "T2"), 48: ("tom", "T1"), 50: ("tom", "T1"),
    42: ("hat", "HH"), 44: ("hat", "HF"), 46: ("hat", "HO"),
    49: ("cymbal", "CR"), 57: ("cymbal", "CR2"), 52: ("cymbal", "CR"), 55: ("cymbal", "CR"),
    51: ("cymbal", "RD"), 59: ("cymbal", "RD"), 53: ("cymbal", "RB"),
}
STEM_BANDS = {"kick": ("kick", 40, 150), "snare": ("snare", 150, 6000)}


def read_reference(path: Path) -> list[tuple[float, int, int]]:
    """(seconds in the tab's own tempo map, pitch, velocity) of channel-10 note-ons."""
    out, t = [], 0.0
    for msg in mido.MidiFile(str(path)):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and msg.channel == 9:
            out.append((t, msg.note, msg.velocity))
    return out


def stem_onsets(stems_dir: Path, cls: str, n_keep: int) -> np.ndarray:
    """The n_keep strongest onsets of a 2 ms RMS log-flux envelope (local maxima, >= 50 ms apart).

    Keeping about as many onsets as the tab has notes keeps the alignment score discriminative."""
    stem, lo, hi = STEM_BANDS[cls]
    y, sr = sf.read(str(stems_dir / f"{stem}.wav"), always_2d=True); y = y.mean(1)
    yb = sosfiltfilt(butter(4, [lo, hi], btype="band", fs=sr, output="sos"), y)
    hop = int(round(0.002 * sr)); n = len(yb) // hop; fr = hop / sr
    e = np.log(np.sqrt(np.mean(yb[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-6)
    f = np.maximum(0, e - np.r_[e[:5], e[:-5]])  # rise over 10 ms
    w = int(0.025 / fr)
    pad = np.pad(f, w, mode="edge")
    loc_max = np.max(np.stack([pad[k: k + n] for k in range(2 * w + 1)]), axis=0)
    idx = np.flatnonzero((f >= loc_max) & (f > 0))
    idx = idx[np.argsort(f[idx])[::-1]]
    keep: list[int] = []
    taken = np.zeros(n, dtype=bool)
    for i in idx:
        if not taken[max(0, i - w): i + w + 1].any():
            keep.append(i); taken[i] = True
            if len(keep) >= n_keep:
                break
    return np.sort(np.array(keep)) * fr


def _near(ons: np.ndarray, t: np.ndarray, tol: float) -> int:
    """Reference notes with a stem onset within tol (vectorized; a fast proxy for one-to-one matching)."""
    if len(ons) == 0 or len(t) == 0:
        return 0
    i = np.clip(np.searchsorted(ons, t), 1, len(ons) - 1)
    d = np.minimum(np.abs(ons[i] - t), np.abs(ons[i - 1] - t))
    return int(np.sum(d <= tol))


def n_matches(ons: dict, ref: dict, warp, tol=0.03) -> int:
    return sum(_near(ons[c], warp(ref[c]), tol) for c in ("kick", "snare"))


def align_reference(stems_dir: Path, t_ref: np.ndarray, cls: np.ndarray, scale_span=0.0015):
    """Fit tab time -> audio time from kick/snare stem onsets. Returns (warp, info)."""
    ref_ks = {c: np.sort(t_ref[cls == c]) for c in ("kick", "snare")}
    ons = {c: stem_onsets(stems_dir, c, int(1.3 * len(ref_ks[c]))) for c in ("kick", "snare")}

    # 1) global offset at scale 1, then scale around it
    o_best = max(np.arange(-10, 20, 0.005), key=lambda o: n_matches(ons, ref_ks, lambda x: x + o))
    cands = []
    for sc in np.arange(1 - scale_span, 1 + scale_span + 1e-5, 0.0001):
        for o in np.arange(o_best - 0.6, o_best + 0.6, 0.005):
            cands.append((n_matches(ons, ref_ks, lambda x: x * sc + o), sc, o))
    m_glob, scale, offset = max(cands)

    # 2) local refinement: 10 s windows (5 s hop), extra shift within +-0.3 s
    g = {c: ref_ks[c] * scale + offset for c in ref_ks}
    centers, shifts = [], []
    for c0 in np.arange(min(g["kick"].min(), g["snare"].min()), max(g["kick"].max(), g["snare"].max()), 5.0):
        sub = {c: g[c][(g[c] >= c0) & (g[c] < c0 + 10)] for c in g}
        if sum(len(v) for v in sub.values()) < 8:
            continue
        best = max(np.arange(-0.3, 0.3001, 0.002), key=lambda d: (n_matches(ons, sub, lambda x: x + d, 0.025), -abs(d)))
        centers.append(c0 + 5.0); shifts.append(float(best))
    shifts_s = medfilt(np.array(shifts), 5)
    warp = lambda x: x * scale + offset + np.interp(x * scale + offset, centers, shifts_s)

    # 3) check: share of reference kicks/snares with a stem onset within 25 ms, vs the same reference shifted 100 ms
    chk = {}
    for c in ("kick", "snare"):
        al = np.sort(warp(ref_ks[c]))
        chk[c] = {"aligned_within_25ms": round(len(match(ons[c], al, 0.025)[0]) / len(al), 3),
                  "control_shift_100ms": round(len(match(ons[c], al + 0.1, 0.025)[0]) / len(al), 3),
                  "median_abs_err_ms": round(float(np.median([np.min(np.abs(ons[c] - t)) for t in al])) * 1000, 1),
                  "stem_onsets_kept": int(len(ons[c]))}
    info = {"global_scale": round(float(scale), 5), "global_offset_s": round(float(offset), 3),
            "global_matches_30ms": int(m_glob), "ref_kick_snare": int(len(ref_ks["kick"]) + len(ref_ks["snare"])),
            "local_shift_ms": {"min": round(float(shifts_s.min()) * 1000, 1), "median": round(float(np.median(shifts_s)) * 1000, 1),
                               "max": round(float(shifts_s.max()) * 1000, 1), "windows": len(centers)},
            "check": chk}
    return warp, info


def main() -> None:
    report = {}
    for key, mid in REFS.items():
        song = SONGS[key]
        raw = read_reference(mid)
        unmapped = sorted({int(p) for _, p, _ in raw if p not in PITCH})
        t_ref = np.array([t for t, p, _ in raw if p in PITCH]); pitch = np.array([p for _, p, _ in raw if p in PITCH])
        warp, al_info = align_reference(song.bench_dir / "stems", t_ref, np.array([PITCH[p][0] for p in pitch]))
        t_al = warp(t_ref)
        rows = [(float(t), PITCH[p][0], PITCH[p][1], 100, 1.0) for t, p in zip(t_al, pitch)]
        write_hits(OUT / key / "hits_REF.csv", rows)
        info = {"reference_file": str(mid.relative_to(HERE)), "ref_notes": int(len(t_ref)), "unmapped_pitches": unmapped,
                "ref_length_s": round(float(mido.MidiFile(str(mid)).length), 2),
                "audio_length_s": round(sf.info(str(song.drum_stem)).duration, 2),
                **al_info, "aligned_span_s": [round(float(t_al.min()), 2), round(float(t_al.max()), 2)]}
        report[key] = info
        print(key, json.dumps(info, ensure_ascii=False))
    path = OUT / "reference_alignment.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**old, **report}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
