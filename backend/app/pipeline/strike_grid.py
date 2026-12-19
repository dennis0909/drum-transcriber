"""Time-domain checks between onset fusion and notation. No reference scores at runtime."""

from bisect import bisect_left
from statistics import median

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
