"""Recover a second voice only when the mix and the separated recording support it."""
from bisect import bisect_left

import numpy as np

from app.models.score import HitEvent, UPPER_VOICES
from app.pipeline import event_trace as trace

FAMILIES = ({"BD"}, {"SD", "SR", "SG"}, {"T1", "T2", "FT"}, {"HH", "HO", "HS"})
CYMBALS = {"HH", "HO", "HS", "CR", "CR2", "RC", "RD", "RB"}


def _slots(bars):
    for bar in bars:
        if bar.is_tacet:
            continue
        tuplets = {group.beat: group.hits for group in bar.tuplets}
        for beat, (left, right) in enumerate(zip(bar.beat_times, [*bar.beat_times[1:], bar.end_sec])):
            slots = tuplets.get(beat, bar.grid_16[4 * beat:4 * beat + 4])
            for j, slot in enumerate(slots):
                yield bar, left + (right - left) * j / len(slots), slot


def _levels(y, sr):
    # 5 ms RMS bins retain the initial transient without relying on a single sample.
    hop = round(sr * .005)
    frames = y[:len(y) // hop * hop].reshape(-1, hop)
    return 10 * np.log10(np.mean(np.square(frames), axis=1) + 1e-12)


def _near(times, t, radius):
    n = bisect_left(times, t - radius)
    return n < len(times) and times[n] <= t + radius


def recover_masked_hits(bars, audio, sub, mid, ev, mix, sr):
    """A conservative second pass. Never remove, move or replace an existing strike."""
    if not ev.available or mix is None or not mix.available:
        return
    envelopes = [_levels(y, sr) for y in
                 (audio["kick"], audio["snare"], audio["toms"], audio["hh"], sub, mid)]
    limit = min(map(len, envelopes))
    slots = list(_slots(bars))
    occupied = [sorted(t for _, t, slot in slots if any(e.v in family for e in slot))
                for family in FAMILIES]
    measured = [sorted(e.time_sec for _, _, slot in slots for e in slot
                       if e.v in family and e.time_sec is not None) for family in FAMILIES]
    # Weak tom energy under a loud snare is usually bleed. Require repeated,
    # independent TT detections along a run of snare strikes.
    tom_run = [t for t in occupied[1] if ev.at(t, "TT", .04) >= .30]
    # An open offbeat hat often bleeds into the next quarter or sixteenth.
    # Do not interpret those tails as a new hand stroke.
    offbeat = set()
    for bar in bars:
        def hats(slots):
            return sum(any(e.v in FAMILIES[3] for e in slot) for slot in slots)
        if hats(bar.grid_16[2::4]) >= 3 and hats(bar.grid_16[::4]) <= 1:
            offbeat.add(bar.bar)
    open_hats = sorted(t for _, t, slot in slots if any(e.v == "HO" for e in slot))
    last = [-1.] * 4
    for bar, t, slot in slots:
        j = round(t * sr / round(sr * .005))
        if j < 15 or j + 9 >= limit:
            continue
        voices = {e.v for e in slot}
        peaks = [float(y[j-5:j+9].max()) for y in envelopes]

        def rise(k):
            return peaks[k] - float(envelopes[k][j-14:j-6].mean())

        def add(k, v, rule):
            if t - last[k] < .080 or _near(occupied[k], t, .080) or _near(measured[k], t, .080):
                return
            if k and sum(e.v in UPPER_VOICES for e in slot) >= 2:
                return
            if not k and sum(e.v not in UPPER_VOICES for e in slot) >= 2:
                return
            velocity = int(np.clip(115 + 1.4 * peaks[k], 45, 108))
            slot.append(HitEvent(v=v, vel=velocity, time_sec=round(t, 4), confidence=.65))
            last[k] = t
            trace.record("grid", t, v, rule, "recovered", bar=bar.bar)
            bar.confidence = min(bar.confidence, .72)
            bar.needs_review = True
            reason = "分軌交叉比對補音"
            if reason not in bar.review_reason:
                bar.review_reason = " / ".join(filter(None, [bar.review_reason, reason]))

        snare = bool(voices & FAMILIES[1])
        if "BD" not in voices and not voices & FAMILIES[2] and peaks[0] > -32:
            bd, original = ev.at(t, "BD", .04), mix.at(t, "BD", .04)
            strong = (original >= .20 or bd >= .35) and rise(0) > 4
            masked = snare and original >= .08 and (
                (bd > .03 and rise(0) > 12) or (peaks[0] > -25 and rise(0) > 7)
            )
            if (strong or masked) and (peaks[4] > peaks[5] or original > .35):
                add(0, "BD", "kick_attack")
        if not snare and peaks[1] > -33:
            sd = ev.at(t, "SD", .04)
            original = mix.at(t, "SD", .04)
            # A rapid second snare can arrive before the first attack decays.
            repeated = sd > .22 and original > .12 and peaks[1] > -20 and rise(1) > 3
            if repeated or (rise(1) > 7 and (sd >= .38 or (sd > .09 and original > .13))):
                add(1, "SD", "snare_attack")
        if snare and ev.at(t, "SD", .04) >= .50 and not voices & FAMILIES[2] and peaks[2] > -61:
            if ev.at(t, "TT", .04) >= .20 and mix.at(t, "TT", .04) >= .06:
                if _near(tom_run, t-.20, .105) or _near(tom_run, t+.20, .105):
                    add(2, "FT", "repeated_unison")
        if bar.bar not in offbeat and "HF" not in voices and not voices & CYMBALS:
            # A preceding open hat can keep both detectors active through the
            # next sixteenth. Require a fresh attack before adding a stick hit.
            if _near(open_hats, t - .10, .06) and rise(3) < 3:
                continue
            hh, original = ev.at(t, "HH", .04), mix.at(t, "HH", .04)
            if ((hh >= .27 and original >= .22 and peaks[3] > -44 and rise(3) > 1)
                    or (hh > .48 and peaks[3] > -62 and (original > .24 or rise(3) > 6))
                    or (original > .34 and rise(3) > 7 and peaks[3] > -38 and hh > .10)):
                add(3, "HH", "hat_attack")

    # Repeated quarter crashes with a loud wash between them may hide eighths.
    # A sustained tail alone must never produce additional notes.
    for bar in bars:
        if bar.is_tacet or bar.tuplets or len(bar.beat_times) != 4:
            continue
        if sum(any(e.v == "CR" for e in slot) for slot in bar.grid_16[::4]) < 3:
            continue
        if any(e.v in CYMBALS for slot in bar.grid_16[2::4] for e in slot):
            continue
        sustained = 0
        for a, b in zip(bar.beat_times, [*bar.beat_times[1:], bar.end_sec]):
            idx = int((a + b) / 2 * sr)
            pad = round(.04 * sr)
            if idx < pad or idx + pad > len(audio["hh"]):
                continue
            wash = audio["hh"][idx-pad:idx+pad] + audio["crash"][idx-pad:idx+pad]
            sustained += int(np.mean(wash ** 2) > .012 ** 2)
        if sustained >= 3:
            bar.needs_review = True
            bar.review_reason = " / ".join(filter(None, [bar.review_reason, "鈸延音密集，請核對反拍"]))
