"""Evidence diagnostics: compare a transcription with ADTOF frame activations and with its own timing.

ADTOF (trained on real recordings) is an independent second opinion on drum *family* (BD/SD/TT/HH/CY);
the separated stems can misroute instruments, so large disagreements point at fusion errors.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from app.models.score import BarData, HitEvent, ScoreDocument, TupletGroup
from app.pipeline.adtof_adapter import ACT_CACHE_NAME, ADTOF_CLASS_ORDER, ADTOF_FPS, MIX_ACT_CACHE_NAME

FAMILY_COL: dict[str, int] = {
    "BD": 0,
    "SD": 1, "SR": 1, "SG": 1,
    "T1": 2, "T2": 2, "FT": 2,
    "HH": 3, "HO": 3, "HS": 3, "HF": 3,
    "RD": 4, "RB": 4, "CR": 4, "CR2": 4, "RC": 4,
}
COL_NAMES = ("BD", "SD", "TT", "HH", "CY")
CYMBAL_VOICES = frozenset({"HH", "HO", "HS", "HF", "RD", "RB", "CR", "CR2", "RC"})


def iter_events(score: ScoreDocument) -> Iterator[tuple[BarData, int, Optional[TupletGroup], HitEvent]]:
    for bar in score.bars:
        for slot, events in enumerate(bar.grid_16):
            for ev in events:
                yield bar, slot, None, ev
        for tg in bar.tuplets:
            for slot, events in enumerate(tg.hits):
                for ev in events:
                    yield bar, slot, tg, ev


def load_activations(project_dir: Path) -> Optional[np.ndarray]:
    """Cached ADTOF [T, 5] activations written by Stage 3 (no inference here)."""
    path = Path(project_dir) / "stems" / ACT_CACHE_NAME
    if not path.exists():
        return None
    with np.load(path) as data:
        return np.asarray(data["act"], dtype=np.float32)


def load_mix_activations(project_dir: Path) -> Optional[np.ndarray]:
    """Cached ADTOF activations of the unseparated song (Stage 3 second opinion), if any."""
    path = Path(project_dir) / MIX_ACT_CACHE_NAME
    if not path.exists():
        return None
    with np.load(path) as data:
        return np.asarray(data["act"], dtype=np.float32)


def act_at(act: np.ndarray, t: float, col: int, win: float = 0.03) -> float:
    i0 = max(0, int(round((t - win) * ADTOF_FPS)))
    i1 = min(len(act), int(round((t + win) * ADTOF_FPS)) + 1)
    return float(np.max(act[i0:i1, col])) if i1 > i0 else 0.0


def strong_disagreements(
    score: ScoreDocument, act: np.ndarray, on: float = 0.5, off: float = 0.2, mix_act: Optional[np.ndarray] = None
) -> Counter:
    """Events whose family ADTOF rules out (< off) while confidently hearing another (>= on), e.g. 'SD->TT'.

    With ``mix_act``, a disagreement is dropped when ADTOF on the unseparated mix clearly backs the written
    family (>= 0.3 and >= 2x the stem model's pick): human tabs showed the stem model is the one wrong there.
    """
    out: Counter = Counter()
    for _, _, _, ev in iter_events(score):
        if ev.time_sec is None or ev.v == "RC":
            continue
        fam = FAMILY_COL[ev.v]
        group = (0, 1, 2) if fam <= 2 else (3, 4)
        acts = {c: act_at(act, ev.time_sec, c) for c in group}
        best = max(group, key=lambda c: acts[c])
        if best != fam and acts[best] >= on and acts[fam] < off:
            if mix_act is not None:
                m_fam, m_best = act_at(mix_act, ev.time_sec, fam), act_at(mix_act, ev.time_sec, best)
                if m_fam >= 0.3 and m_fam >= 2.0 * m_best:
                    continue
            out[f"{ev.v}->{COL_NAMES[best]}"] += 1
    return out


def unevidenced_events(score: ScoreDocument, act: np.ndarray, voices: frozenset[str], cols: tuple[int, ...], min_act: float) -> list[tuple[int, int, str]]:
    """(bar, slot, voice) of events where every listed ADTOF column stays below ``min_act``."""
    out = []
    for bar, slot, _, ev in iter_events(score):
        if ev.v in voices and ev.time_sec is not None:
            if max(act_at(act, ev.time_sec, c) for c in cols) < min_act:
                out.append((bar.bar, slot, ev.v))
    return out


def dropped_confident_peaks(
    score: ScoreDocument,
    peaks: dict[str, list[tuple[float, float]]],
    p_min: float = 0.5,
    tol: float = 0.04,
) -> dict[str, tuple[int, int]]:
    """Per ADTOF class: (peaks >= p_min with no same-family event within tol, total such peaks) in active bars."""
    fam_times: dict[int, list[float]] = {c: [] for c in range(5)}
    for _, _, _, ev in iter_events(score):
        if ev.time_sec is None:
            continue
        fam = FAMILY_COL[ev.v]
        for c in ((3, 4) if fam >= 3 else (fam,)):
            fam_times[c].append(ev.time_sec)
    active = [(b.start_sec - 0.04, b.end_sec) for b in score.bars if not b.is_tacet]
    out: dict[str, tuple[int, int]] = {}
    for col, name in enumerate(ADTOF_CLASS_ORDER):
        times = np.array(sorted(fam_times[col]))
        dropped = total = 0
        for t, p in peaks.get(name, []):
            if p < p_min or not any(a <= t < b for a, b in active):
                continue
            total += 1
            if len(times) == 0 or float(np.min(np.abs(times - t))) > tol:
                dropped += 1
        out[name] = (dropped, total)
    return out


def unison_offset_ms(score: ScoreDocument) -> Optional[float]:
    """Median (cymbal/snare time - kick time) for hits sharing a 16th slot; ~0 when per-stem onsets agree."""
    diffs = []
    for bar in score.bars:
        for events in bar.grid_16:
            kick = [e.time_sec for e in events if e.v == "BD" and e.time_sec is not None]
            other = [e.time_sec for e in events if e.v in ("HH", "HO", "HS", "CR", "SD", "SR") and e.time_sec is not None]
            if kick and other:
                diffs.append((other[0] - kick[0]) * 1000.0)
    return float(np.median(diffs)) if diffs else None


def beat_grid_stats(score: ScoreDocument) -> dict[str, float]:
    beats = np.array([t for b in score.bars if not b.is_tacet for t in b.beat_times])
    ibi = np.diff(beats)
    ibi = ibi[(ibi > 0.2) & (ibi < 1.2)]
    dibi = np.abs(np.diff(ibi)) * 1000.0 if len(ibi) > 2 else np.array([0.0])
    offsets = []
    for bar in score.bars:
        if bar.is_tacet:
            continue
        for beat_idx, bt in enumerate(bar.beat_times):
            slot = beat_idx * 4
            if slot < len(bar.grid_16):
                for e in bar.grid_16[slot]:
                    if e.v in ("BD", "SD", "SR") and e.time_sec is not None:
                        offsets.append((e.time_sec - bt) * 1000.0)
    off = np.array(offsets) if offsets else np.array([0.0])
    return {
        "dibi_med_ms": float(np.median(dibi)),
        "dibi_p90_ms": float(np.percentile(dibi, 90)),
        "onbeat_offset_med_ms": float(np.median(off)),
        "onbeat_offset_iqr_ms": float(np.percentile(off, 75) - np.percentile(off, 25)),
    }


def ambiguous_rate(score: ScoreDocument, thresh: float = 0.3) -> float:
    """Share of 16th-grid events whose onset sits more than ``thresh`` of a slot away from the slot."""
    total = amb = 0
    for bar in score.bars:
        if bar.is_tacet:
            continue
        bts = list(bar.beat_times) + [bar.end_sec]
        for slot, events in enumerate(bar.grid_16):
            beat = slot // 4
            if beat + 1 >= len(bts):
                continue
            slot_dur = (bts[beat + 1] - bts[beat]) / 4.0
            grid_t = bts[beat] + (slot % 4) * slot_dur
            for e in events:
                if e.time_sec is None:
                    continue
                total += 1
                amb += int(abs(e.time_sec - grid_t) / max(slot_dur, 1e-4) > thresh)
    return amb / total if total else 0.0


def explain_candidate(rows, seconds, voices, tolerance=.035):
    """Look up nearby evidence, never label a missing detection as a rejected hit."""
    # Detector rows use stem names, while the grid uses kit voices.
    # Include earlier evidence without conflating e.g. T1 with a final FT.
    families = {"BD": ("kick",), "SD": ("snare",), "SG": ("snare",), "SR": ("snare",),
                "T1": ("toms",), "T2": ("toms",), "FT": ("toms",), "HH": ("hh",),
                "HO": ("hh",), "HS": ("hh",), "CR": ("crash", "cymbals"), "RD": ("ride", "cymbals")}
    allowed = set(voices)
    for v in voices:
        allowed.update(families.get(v, ()))
    rows = list(rows)
    nearby = [r for r in rows if r.get("voice") in allowed and abs(r["time"]-seconds) <= tolerance]
    if not nearby:
        return "unknown" if any(r["outcome"] == "truncated" for r in rows) else "no_candidate"
    for status in ("render_shadowed", "rerouted", "merged", "rejected"):
        if any(r["outcome"] == status for r in nearby):
            return status
    if any(r["rule"] == "final" for r in nearby):
        return "kept"
    return "unresolved"


def review_risks(bars):
    """Separate coverage from timing. Flag omissions, never invent a hit."""
    for i, bar in enumerate(bars):
        if bar.is_tacet:
            continue
        def voices(b):
            return Counter(e.v for sl in b.grid_16 + [s for g in b.tuplets for s in g.hits] for e in sl)
        counts = voices(bar)
        reason = ""
        if not counts:
            bar.confidence = min(.4, bar.confidence)
            reason = "非休止空節，請比對原鼓或確認停拍"
        elif bar.section_code and not bar.cue:
            # Compare equivalent positions, not arbitrary sparse fills.
            peers = [voices(bars[j]) for j in (i-4,i+4)
                     if 0 <= j < len(bars) and not bars[j].is_tacet
                     and bars[j].section_code == bar.section_code and not bars[j].cue]
            if len(peers) == 2:
                missing = [v for v,n in (peers[0] & peers[1]).items()
                           if n >= 3 and counts[v] == 0]
                if missing:
                    reason = "重複樂句缺少 " + "／".join(missing) + "，可能是刻意留白"
        if reason:
            bar.needs_review = True
            if reason not in bar.review_reason:
                bar.review_reason = " / ".join(filter(None,[bar.review_reason,reason]))
