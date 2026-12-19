"""Time-domain checks between onset fusion and notation. No reference scores at runtime."""

from bisect import bisect_left
from statistics import median

from app.models.score import BarData, TupletGroup
from app.pipeline import event_trace as trace


def _isolated_kick(beats, j, target, duration, kicks, drum, mix):
    """Resolve an isolated displaced beat only with matching mix and drum attacks."""
    if not (drum and drum.available and mix and mix.available):
        return False
    if abs(beats[j] - target) < 0.050:
        return False
    # Guard genuine tempo changes, drags, fills and anticipations.
    if any(abs(beats[j + k] - (target + k * duration)) > 0.020
           for k in (-3, -2, -1, 1, 2, 3)):
        return False
    nearby = kicks[bisect_left(kicks, target - 0.090):bisect_left(kicks, target + 0.090)]
    if len(nearby) != 1 or abs(nearby[0] - target) > 0.030:
        return False
    if abs(nearby[0] - beats[j]) <= abs(nearby[0] - target) + 0.010:
        return False
    return (drum.at(nearby[0], "BD", 0.015) >= 0.25
            and mix.at(nearby[0], "BD", 0.015) >= 0.55)


def repair_phase(frames, hits, drum=None, mix=None):
    """Repair a short excursion only if both surrounding grids AND the attacks agree.

    Fit the two shoulders of a 16-beat window, never extrapolate into a break.
    A persistent step, a ramp or an unsupported region retains its original timing.
    """
    times = sorted(h.time_sec for h in hits if h.voice in ("BD", "SD", "SR"))
    kicks = sorted(h.time_sec for h in hits if h.voice == "BD")
    if not times:
        return
    points = [
        (i, k) for i, bar in enumerate(frames) for k in range(len(bar["beat_times"]))
    ]
    beats = [frames[i]["beat_times"][k] for i, k in points]
    changes = {}
    for j in range(8, len(beats) - 8):
        if any(
            frames[i].get("tempo_edit") or frames[i]["is_tacet"]
            for i, k in points[j - 8 : j + 9]
        ):
            continue
        # Allow one stray shoulder beat, but require stable tempo on both sides.
        d = (beats[j + 8] - beats[j - 8]) / 16
        if not 0.24 <= d <= 1:
            continue
        target = beats[j - 8] + 8 * d
        if not 0.025 < abs(beats[j] - target) < min(0.092, 0.19 * d):
            continue
        shoulders = [beats[j + a] - a * d for a in (-8, -7, -6, -5, 5, 6, 7, 8)]
        if sum(abs(u - target) > 0.021 for u in shoulders) > 1:
            continue
        target = median(shoulders)
        near = times[
            bisect_left(times, target - 0.09) : bisect_left(times, target + 0.09)
        ]
        if not near or min(abs(t - target) for t in near) > 0.029:
            continue
        if median(abs(t - target) for t in near) + 0.018 >= median(
            abs(t - beats[j]) for t in near
        ) and not (len(near) == 1 and _isolated_kick(
            beats, j, target, d, kicks, drum, mix
        )):
            continue
        if beats[j - 1] + 0.7 * d < target < beats[j + 1] - 0.7 * d:
            changes[j] = round(target, 4)
    for j, t in changes.items():
        i, k = points[j]
        bar = frames[i]
        trace.record(
            "grid",
            t,
            "beat",
            "local_phase",
            "adjusted",
            previous=beats[j],
            bar=bar["bar"],
        )
        bar["beat_times"][k] = t
        if k == 0:
            bar["start_sec"] = frames[i - 1]["end_sec"] = t
        for f in [frames[i - 1], bar] if k == 0 else [bar]:
            f["local_bpm"] = round(
                60 * len(f["beat_times"]) / (f["end_sec"] - f["start_sec"]), 1
            )


def _mix_attack(audio, t):
    """Locate a sharp broadband attack using 4 ms energy increments."""
    import numpy as np

    sr = audio.samplerate
    start = max(0, round((t - .095) * sr))
    audio.seek(start)
    y = audio.read(round(.19 * sr), dtype="float32", always_2d=True)
    hop = round(.002 * sr)
    if len(y) < 90 * hop:
        return None
    energy = np.linalg.norm(y[:len(y)//hop*hop].reshape(-1, hop*y.shape[1]), axis=1)
    rise = energy[2:] - energy[:-2]
    j = int(np.argmax(rise))
    if rise[j] <= max(.001, 3 * np.median(np.abs(rise))):
        return None
    return (start + (j + 1.5)*hop) / sr


def stabilize_beats(frames, drum, mix_audio):
    """Require an independent transient in the original recording."""
    if mix_audio is None or drum is None or not drum.available:
        return
    import soundfile as sf

    try:
        audio = sf.SoundFile(mix_audio)
    except (OSError, sf.LibsndfileError):
        # Some formats are available only through the importer's ffmpeg decoder.
        return
    with audio:
        _stabilize_beats(frames, drum, audio)


def _stabilize_beats(frames, drum, audio):
    """Correct isolated early/late interior beats, never rescale a passage.

    Fit the pulse without the suspect beat. A genuine change of pace has
    different slopes either side, and a pushed stroke on a steady grid has
    no compensated period error. Neither should move the Click.
    """
    points = [(bar, k, t) for bar in frames for k, t in enumerate(bar["beat_times"])]
    for j in range(4, len(points) - 4):
        bar, k, t = points[j]
        window = points[j - 4:j + 5]
        if not k or any(b.get("tempo_edit") or b.get("original_beats") or b["is_tacet"]
                        for b, _, _ in window):
            continue
        left, right = (t - points[j - 1][2]), (points[j + 1][2] - t)
        if abs(left - right) < .014:
            continue
        before = (points[j-1][2] - points[j-4][2]) / 3
        after = (points[j+4][2] - points[j+1][2]) / 3
        period = (points[j+4][2] - points[j-4][2]) / 8
        if not .24 <= period <= 1 or abs(before-after) > .035 * period:
            continue
        offsets = [u - (i-4)*period for i, (_, _, u) in enumerate(window) if i != 4]
        target = median(offsets)
        if max(abs(x-target) for x in offsets) > min(.020, .05*period):
            continue
        if not .007 <= abs(target-t) <= min(.080, .15*period):
            continue
        midpoint = (points[j-1][2] + points[j+1][2]) / 2
        if abs(t-midpoint) - abs(target-midpoint) < .004:
            continue
        # Never force a beat into silence or away from a competing stroke.
        peaks = [drum.peak_time(t, v, .085) for v in ("BD", "SD", "HH", "CY")
                 if drum.at(t, v, .085) >= .45]
        if (peaks and min(abs(p-target) for p in peaks) <= .018
                and all(abs(p-target) + .003 < abs(p-t) for p in peaks)):
            try:
                attack = _mix_attack(audio, t)
            except (OSError, RuntimeError):
                # A non-seekable recording cannot verify any further moves.
                return
            if (attack is not None and abs(attack-target) <= .015
                    and abs(attack-target) + .003 < abs(attack-t)):
                bar["beat_times"][k] = round(target, 6)


def repeated_strokes(items, duration):
    """A shared beat may need a finer grid even when only the feet subdivide it."""
    for i, (a, h) in enumerate(items):
        if h.voice not in ("BD", "SD", "SG", "SR", "T1", "T2", "FT"):
            continue
        for b, g in items[i + 1 :]:
            # A quiet SD may be reclassified as SG after quantization.
            # Only split mixed snare strokes if they share a 16th slot.
            if h.voice != g.voice and {h.voice, g.voice} != {"SG", "SD"}:
                continue
            if "SG" in (h.voice, g.voice) and round(a * 4) != round(b * 4):
                continue
            if not 0.037 <= (b - a) * duration <= 0.120:
                continue
            left, right = round(a * 8), round(b * 8)
            if (
                0 <= left < right < 8
                and right - left == 1
                and max(abs(a * 8 - left), abs(b * 8 - right)) <= 0.38
            ):
                return True
    return False


def _subdivision_vote(slots, left, right):
    """A beat votes once, even if both hands and the kick land together."""
    if slots[2] or right <= left:
        return -1  # An eighth on the midpoint cannot be written as a triplet.
    evidence = False
    for index, third in ((1, 1 / 3), (3, 2 / 3)):
        target = left + third * (right - left)
        for hit in slots[index]:
            # Every displaced hit must be closer to its new slot. A straight
            # sixteenth is 1/12 beat away, so stay inside half that distance.
            if hit.time_sec is None or abs(hit.time_sec - target) > min(0.03, (right - left) / 28):
                return -1
            if hit.v != "HF" and hit.confidence >= 0.4:
                evidence = True
    return int(evidence)


def adapt_triplet_grid(bars: list[BarData], frames: list[dict]) -> None:
    """Resolve sparse shuffle patterns after articulation and limb decisions.

    Only re-space existing strokes. Never add, merge, revoice or delete them.
    Dense tuplets and fast doubles already have their own subdivision.
    """
    run: list[tuple[BarData, int, int]] = []

    def finish():
        for i, (bar, beat, vote) in enumerate(run):
            if vote != 1:
                continue
            # Require four independent beats in the local eleven-beat window
            # and more evidence for thirds than straight subdivisions.
            votes = [v for _, _, v in run[max(0, i - 5):i + 6]]
            if votes.count(1) < 4 or votes.count(1) <= votes.count(-1):
                continue
            start = beat * 4
            grid = bar.grid_16[start:start + 4]
            group = TupletGroup(beat=beat, division=3, hits=[grid[0], grid[1], grid[3]])
            bar.grid_16[start:start + 4] = [[], [], [], []]
            bar.tuplets.append(group)
            bar.tuplets.sort(key=lambda item: item.beat)
            bar.needs_review = True
            if "三連音律動" not in bar.review_reason:
                bar.review_reason = " / ".join(filter(None, (bar.review_reason, "三連音律動")))
        run.clear()

    previous = None
    for bar, frame in zip(bars, frames, strict=True):
        if previous is not None and abs(bar.start_sec - previous) > 0.001:
            finish()
        previous = bar.end_sec
        if bar.is_tacet or bar.tempo_edit or frame.get("tempo_edit") or frame.get("original_beats"):
            finish()
            continue
        occupied = {g.beat for g in bar.tuplets}
        times = [*bar.beat_times, bar.end_sec]
        for beat, (left, right) in enumerate(zip(times, times[1:])):
            if beat in occupied:
                run.append((bar, beat, 0))
                continue
            slots = bar.grid_16[beat * 4:beat * 4 + 4]
            run.append((bar, beat, _subdivision_vote(slots, left, right)))
    finish()
