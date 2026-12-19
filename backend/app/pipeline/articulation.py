"""Conservative, song-relative articulation decisions after broad voice detection."""

from statistics import median

import numpy as np
from scipy.signal import find_peaks

from app.models.score import HitEvent, UPPER_VOICES
from app.pipeline.nuance import _level, _mark
from app.pipeline.recovery import CYMBALS, _slots


def _modes(y, sr, t):
    # A single strong harmonic is insufficient evidence for a second drum.
    start = max(0, round(t * sr))
    x = y[start : start + round(0.135 * sr)]
    if len(x) < 0.09 * sr or np.mean(x * x) < 1e-4:
        return []
    n = 2 << (len(x) - 1).bit_length()
    scale = sr / n
    spectrum = 20 * np.log10(np.abs(np.fft.rfft(x * np.hanning(len(x)), n)) + 1e-9)
    peaks = find_peaks(
        spectrum[: round(320 / scale)], distance=max(1, round(23 / scale)), prominence=3
    )[0]
    if not len(peaks):
        return []
    peak = max(spectrum[peaks])
    return [(i * scale, spectrum[i] - peak) for i in peaks if spectrum[i] >= peak - 15]


def paired_toms(bars, y, sr):
    """Learn high tom pitch from isolated strikes; require repeated two-mode attacks."""
    high = []
    candidates = []
    for bar, t, slot in _slots(bars):
        hands = [e for e in slot if e.v in UPPER_VOICES]
        if len(hands) != 1 or hands[0].v not in ("FT", "T1"):
            continue
        e = hands[0]
        modes = _modes(y, sr, t)
        if e.v == "T1":
            high.extend(f for f, db in modes if db == 0 and 125 <= f <= 245)
        elif t in bar.beat_times and any(
            65 <= f <= 115 and db >= -3 for f, db in modes
        ):
            candidates.append((bar, t, slot, modes))
    if len(high) < 3:
        return
    center = median(high)
    if median(abs(x - center) for x in high) > 0.09 * center:
        return
    group = []

    def flush():
        if len(group) < 3 or not any(x[3] for x in group):
            return
        for b, t, slot, _ in group:
            slot.append(
                HitEvent(
                    v="T1",
                    vel=next(e.vel for e in slot if e.v == "FT"),
                    time_sec=round(t, 4),
                    confidence=0.6,
                )
            )
            _mark(b, t, "T1", "雙桶鼓同擊候選")

    for b, t, slot, modes in candidates:
        if not any(abs(f - center) < 0.10 * center for f, db in modes):
            continue
        if group and t - group[-1][1] > 2.3 * (b.end_sec - b.start_sec) / len(
            b.beat_times
        ):
            flush()
            group = []
        low = next(f for f, db in modes if 65 <= f <= 115 and db >= -3)
        # Do not interpret a stable second harmonic of a floor tom as another hand.
        independent = any(
            abs(f - center) < 0.10 * center and abs(f - 2 * low) > 0.025 * center
            for f, db in modes
        )
        group.append((b, t, slot, independent))
    flush()


def hat_details(bars, y, sr):
    """Distinguish a sustained eighth-note wash from opening and closing the pedal."""
    # Isolated cutoffs can just be the end of a phrase. Require repeated
    # open-and-close contrast before inferring pedal or partial opening.
    closures = []
    sustained = []
    previous = None
    for b in bars:
        if b.is_tacet or b.tuplets or len(b.beat_times) != 4:
            previous = None
            continue
        anchors = [(t, e) for _, t, slot in _slots([b]) for e in slot if e.v == "HO"]
        # Half open is a contextual estimate. Keep sparse, isolated opens unchanged.
        if len(anchors) >= 5:
            tails = [
                _level(y, sr, t, 0.10, 0.16) - _level(y, sr, t, -0.012, 0.04)
                for t, _ in anchors
            ]
            if (
                -5 < median(tails) < 0
                and median(_level(y, sr, t, -0.05, -0.01) for t, _ in anchors) > -40
            ):
                for (t, e), tail in zip(anchors, tails):
                    if -7 < tail < 3:
                        sustained.append((b, t, e))
        for j, t in enumerate(b.beat_times):
            slot = b.grid_16[4 * j]
            if (
                previous is not None
                and 0.12 < t - previous < 0.4
                and not any(e.v in ("HF", "HH", "HO", "HS") for e in slot)
            ):
                # A sharply cut-off open hat can have very little onset activation.
                before = _level(y, sr, t, -0.065, -0.015)
                after = _level(y, sr, t, 0.06, min(0.14, (t - previous) * 0.8))
                if (
                    before > -43
                    and before - after > 13
                    and _level(y, sr, previous) > -44
                ):
                    closures.append((b, t, slot))
            previous = (
                (t + (b.beat_times + [b.end_sec])[j + 1]) / 2
                if any(e.v == "HO" for e in b.grid_16[4 * j + 2])
                else None
            )

    if len(closures) < 3:
        return
    repeated = [
        (b, t, slot)
        for i, (b, t, slot) in enumerate(closures)
        if any(
            abs(t - u) < b.end_sec - b.start_sec
            for _, u, _ in closures[max(0, i - 1) : i] + closures[i + 1 : i + 2]
        )
    ]
    for b, t, slot in repeated:
        slot.append(HitEvent(v="HF", vel=64, time_sec=round(t, 4), confidence=0.6))
        _mark(b, t, "HF", "開鈸後腳踩候選")
    if len(repeated) >= 8:
        for b, t, e in sustained:
            e.v = "HS"
            e.confidence = min(e.confidence, 0.65)
            _mark(b, t, "HS", "半開鈸候選")


def _hat_sixteenth_evidence(start, end, drum, mix, y, sr):
    """Look for separate attacks on the first three straight sixteenths."""
    step = (end - start) / 4
    if not 0.076 <= step <= 0.180:
        return None
    grid = [start, start + step, start + 2 * step]
    strength = [drum.at(t, "HH") for t in grid]
    if min(strength) < 0.28:
        return None
    support = [mix.at(t, "HH") for t in grid]
    if min(support) < 0.10 or max(support) < 0.30:
        return None
    peaks = [drum.peak_time(t, "HH") for t in grid]
    for i, (left, right) in enumerate(zip(peaks, peaks[1:])):
        if abs(right - left - step) > min(0.033, step / 3):
            return None
        valley = drum.at((left + right) / 2, "HH", 0.005)
        if valley > 0.7 * min(strength[i : i + 2]):
            return None
    if min(_level(y, sr, t) for t in peaks) < -54:
        return None
    return peaks


def recover_hat_runs(bars, y, sr, drum, mix):
    """Recover quiet stick strokes before inferring pedal closes in open-hat grooves."""
    if not drum.available or mix is None or not mix.available:
        return
    run = []

    def finish():
        if len(run) >= 3:
            for bar, slots, peaks in run:
                for slot, t in zip(slots[:2], peaks[:2]):
                    if any(e.v == "HF" or e.v in CYMBALS for e in slot):
                        continue
                    if sum(e.v in UPPER_VOICES for e in slot) >= 2:
                        continue
                    slot.append(HitEvent(v="HH", vel=72, time_sec=round(t, 4), confidence=0.65))
                    _mark(bar, t, "HH", "連續踩鈸手擊候選")
        run.clear()

    previous = None
    for bar in bars:
        if bar.is_tacet or bar.tuplets or bar.tempo_edit:
            finish()
            previous = None
            continue
        if previous is not None and abs(bar.start_sec - previous) > 0.001:
            finish()
        previous = bar.end_sec
        times = [*bar.beat_times, bar.end_sec]
        for beat, (left, right) in enumerate(zip(times, times[1:])):
            slots = bar.grid_16[4 * beat : 4 * beat + 4]
            if len(slots) != 4 or not any(e.v in ("HH", "HO", "HS") for e in slots[2]):
                finish()
                continue
            peaks = _hat_sixteenth_evidence(left, right, drum, mix, y, sr)
            if peaks is None:
                finish()
            else:
                run.append((bar, slots, peaks))
    finish()


def open_hat_eighths(bar, drum, mix) -> set[int]:
    """Keep a measured open hat only when two subsequent eighths confirm the run."""
    if bar.tuplets or bar.tempo_edit or not drum.available or mix is None or not mix.available:
        return set()
    keep = set()
    for beat, (left, right) in enumerate(zip(bar.beat_times, bar.beat_times[1:])):
        start = beat * 4
        tolerance = min(0.03, (right - left) * 0.05)
        for index, t in ((start, left), (start + 2, (left + right) / 2), (start + 4, right)):
            hit = next((e for e in bar.grid_16[index] if e.v == "HO"), None)
            if (hit is None or hit.time_sec is None or hit.confidence < 0.8
                    or abs(hit.time_sec - t) > tolerance):
                break
            if min(drum.at(hit.time_sec, "HH"), mix.at(hit.time_sec, "HH")) < 0.25:
                break
        else:
            # The last hit alone could be a pedal close. Leave it to the
            # existing tail and pedal checks unless the pattern continues.
            keep.add(start)
    return keep
