"""Second-pass articulation and fast subdivisions. No reference labels or song IDs."""
from bisect import bisect_left
from itertools import groupby

import numpy as np
from scipy.signal import butter, sosfilt

from app.models.score import HitEvent, TupletGroup, UPPER_VOICES
from app.pipeline import event_trace as trace
from app.pipeline.recovery import CYMBALS, _slots, _near


def _mark(bar, t, voice, rule):
    bar.needs_review = True
    bar.confidence = min(bar.confidence, .72)
    if rule not in bar.review_reason:
        bar.review_reason = " / ".join(filter(None, (bar.review_reason, rule)))
    trace.record("expression", t, voice, rule, "review", bar=bar.bar)


def _level(y, sr, t, left=-.029, right=.048):
    x = y[max(0, round((t+left)*sr)):max(0, round((t+right)*sr))]
    return float(10*np.log10(1e-12+np.mean(x*x))) if len(x) else -120.


def _db_frames(y, hop):
    blocks = y[:len(y)//hop*hop].reshape(-1, hop)
    return 10*np.log10(1e-12+np.mean(blocks*blocks, axis=1))


def _free(slot):
    return sum(e.v in UPPER_VOICES for e in slot) < 2 and not any(e.v in CYMBALS for e in slot)


def _ghosts(bars, audio, ev, mix, sr):
    y = audio["snare"]
    accents = [_level(y, sr, t) for b,t,slot in _slots(bars)
               if t in b.beat_times and any(e.v in ("SD","SR") for e in slot)]
    if len(accents) < 8:
        return
    baseline = np.median(accents)
    if baseline < -48:
        return
    for b in bars:
        if b.is_tacet:
            continue
        tuplets = {group.beat for group in b.tuplets}
        for beat,(left,right) in enumerate(zip(b.beat_times,[*b.beat_times[1:],b.end_sec])):
            if beat in tuplets:
                continue
            for sub in (1,3):
                t = left + (right-left)*sub/4
                slot = b.grid_16[beat*4+sub]
                sd = next((e for e in slot if e.v == "SD"),None)
                level = _level(y,sr,t)
                if not baseline - 32 <= level < baseline - 6:
                    continue
                if ev.at(t,"SD") < .08 or ev.at(t,"TT") > .45:
                    continue
                if sd:
                    sd.v = "SG"
                    sd.vel = min(55, max(30,round(sd.vel*.47)))
                    sd.confidence = min(.75, sd.confidence)
                else:
                    if (any(e.v in ("SR","SG","T1","T2","FT") for e in slot)
                            or sum(e.v in UPPER_VOICES for e in slot) >= 2):
                        continue
                    if mix is None or mix.at(t,"SD") < .10:
                        continue
                    if _level(y,sr,t,-.012,.026) < _level(y,sr,t,-.065,-.028)+7:
                        continue
                    slot.append(HitEvent(v="SG",vel=42,time_sec=round(t,4),confidence=.61))
                _mark(b,t,"SG","小鼓弱音")


def _rides(bars, audio, ev, mix, sr):
    original = list(_slots(bars))
    anchors = sorted(t for _,t,slot in original if any(e.v in ("RD","RB") for e in slot))
    if len(anchors) < 4:
        return
    # Fill holes in a ride pattern, without turning unrelated hi-hat passages into ride.
    for b,t,slot in original:
        if b.tuplets:
            continue
        eighths = [(u+v)/2 for u,v in zip(b.beat_times,[*b.beat_times[1:],b.end_sec])]
        if t not in b.beat_times and not any(abs(c-t)<1e-5 for c in eighths):
            continue
        hat = next((e for e in slot if e.v in ("HH","HO")),None)
        if hat and t in b.beat_times and t!=b.start_sec:
            # Require a two-sided context and measurable local ride energy,
            # not just the preceding bar's instrument.
            window = 3*(b.end_sec-b.start_sec)
            n = bisect_left(anchors,t)
            if (n>=2 and n+1<len(anchors) and t-anchors[n-2]<window and anchors[n+1]-t<window
                    and _level(audio["ride"],sr,t) > max(-55.,_level(audio["hh"],sr,t)-10)
                    and max(ev.at(t,"CY"), mix.at(t,"CY") if mix else 0.) >= .10):
                hat.v = "RD"
                hat.confidence = min(.65,hat.confidence)
                _mark(b,t,"RD","Ride 與 Hi-Hat 交界")
        if t in b.beat_times or not _free(slot) or _near(anchors,t,.09):
            continue
        n = bisect_left(anchors,t)
        if not (0 < n < len(anchors) and t-anchors[n-1]<.85 and anchors[n]-t<.85):
            continue
        if abs((t-anchors[n-1])-(anchors[n]-t)) > .055:
            continue
        if ev.at(t,"CY",.04)<.42 or ev.at(t,"HH",.04)>.25:
            continue
        if mix is not None and mix.at(t,"CY",.04)<.28:
            continue
        strength = _level(audio["ride"],sr,t)
        if strength < -57 or strength < max(_level(audio[k],sr,t) for k in ("hh","crash"))+3:
            continue
        slot.append(HitEvent(v="RD",vel=78,time_sec=round(t,4),confidence=.68))
        _mark(b,t,"RD","Ride 連擊")


def _wash(bars, audio, sr):
    """Test offbeat contrast over a run, then require a local rise on each candidate."""
    if sr <= 22000:
        return
    def eligible(b):
        if b.is_tacet or b.tuplets or len(b.beat_times) != 4:
            return False
        return (sum(any(e.v=="CR" for e in slot) for slot in b.grid_16[::4]) >= 2
                and not any(e.v in CYMBALS for slot in b.grid_16[2::4] for e in slot))

    for active,run in groupby(bars,key=eligible):
        group = list(run)
        if not active or len(group)<4:
            continue
        points = [(b,(u+v)/2,b.grid_16[4*k+2]) for b in group
                  for k,(u,v) in enumerate(zip(b.beat_times,[*b.beat_times[1:],b.end_sec]))]
        start = max(0,round((group[0].start_sec-.2)*sr))
        end = round((group[-1].end_sec+.2)*sr)
        hop = round(sr*.01)
        centers = np.array([round((t*sr-start)/hop) for _,t,_ in points])
        bands = np.stack([_db_frames(sosfilt(butter(3,cut,fs=sr,btype="highpass",output="sos"),
                                             audio[key][start:end]),hop)
                          for key in ("crash","hh") for cut in (3000,10500)])
        if centers.min()<11 or centers.max()+11>bands.shape[1]:
            continue
        left = bands[:,centers[:,None]+np.arange(-11,-5)]
        middle = bands[:,centers[:,None]+np.arange(-5,5)]
        right = bands[:,centers[:,None]+np.arange(5,11)]
        energy = np.median(middle.mean(2),axis=1)
        contrast = np.median(middle.mean(2)-.5*(left.mean(2)+right.mean(2)),axis=1)
        # Separation spreads a continuous crash wash across both cymbal stems.
        # Ignore isolated tails, flat noise and passages dominated by just the crash stem.
        if energy[2] < -38 or energy[2]-energy[0] < 6 or min(contrast[:2]) < .35:
            continue
        rise = middle.max(2)-left.min(2)
        if np.mean(rise[0] >= 2.) < .55:
            continue
        for j,(b,t,slot) in enumerate(points):
            if not _free(slot) or any(e.v in ("T1","T2","FT") for e in slot):
                continue
            if middle[0,j].max() < -60 or max(rise[:,j]) < 2.:
                continue
            slot.append(HitEvent(v="CR",vel=76,time_sec=round(t,4),confidence=.56))
            _mark(b,t,"CR","疑似反拍 Crash")


def _double_kicks(bars, click, body, sr):
    """Restore a missing 32nd only after a second beater transient and a fresh low attack."""
    hop = round(sr * 0.002)
    hi, lo = (_db_frames(y, hop) for y in (click, body))
    kicks = sorted(t for _, t, s in _slots(bars) if any(e.v == "BD" for e in s))
    raw = sorted(
        e.time_sec
        for _, _, s in _slots(bars)
        for e in s
        if e.v == "BD" and e.time_sec is not None
    )
    if not kicks:
        return

    def peak(t):
        j = round(sr * t / hop)
        return hi[max(0, j - 6) : j + 9].max(initial=-120.0)

    floor = max(-40.0, np.percentile([peak(t) for t in kicks], 75) - 12)
    for b in bars:
        if b.is_tacet:
            continue
        occupied = {g.beat for g in b.tuplets}
        for k, (u, v) in enumerate(zip(b.beat_times, [*b.beat_times[1:], b.end_sec])):
            step = (v - u) / 8
            if k in occupied or not 0.038 <= step <= 0.095:
                continue
            added = {}
            # When fusion kept the second stroke, its measured time may
            # sit midway between sixteenths. Require a fresh attack at both
            # positions before moving that event and recovering the first.
            moves = {}

            def attack_at(t):
                j = round(sr * t / hop)
                if j < 16 or j + 15 >= min(len(hi), len(lo)):
                    return False
                attack = hi[j - 5 : j + 7].max()
                return (
                    attack >= floor
                    and attack >= hi[j - 12 : j - 5].mean() + 7
                    and lo[j : j + 14].max()
                    >= max(-34.0, lo[j - 10 : j - 2].mean() + 5)
                )

            for sub in (1, 3, 5, 7):
                t = u + sub * step
                if not _near(kicks, t, step + 0.005):
                    continue
                if _near(raw, t, step * 0.65):
                    if not attack_at(t):
                        continue
                    for n in (sub - 1, sub + 1):
                        if n >= 8:
                            continue
                        base = t - step
                        slot = b.grid_16[4 * k + n // 2]
                        existing = next(
                            (
                                e
                                for e in slot
                                if e.v == "BD"
                                and e.time_sec is not None
                                and abs(e.time_sec - t) < step * 0.30
                            ),
                            None,
                        )
                        if (
                            existing
                            and not _near(raw, base, step * 0.60)
                            and attack_at(base)
                            and (
                                n == sub - 1
                                or not any(
                                    e.v == "BD" for e in b.grid_16[4 * k + sub // 2]
                                )
                            )
                        ):
                            moves[n] = sub
                            _mark(b, t, "BD", "快速雙踩")
                            break
                    continue
                if not attack_at(t):
                    continue
                added[sub] = HitEvent(
                    v="BD", vel=94, time_sec=round(t, 4), confidence=0.72
                )
                _mark(b, t, "BD", "快速雙踩")
            if added or moves:
                hits = [
                    b.grid_16[k * 4 + j // 2]
                    if j % 2 == 0
                    else [added[j]]
                    if j in added
                    else []
                    for j in range(8)
                ]
                for n, sub in moves.items():
                    e = next(e for e in hits[n] if e.v == "BD")
                    hits[n].remove(e)
                    hits[sub].append(e)
                    hits[sub - 1].append(
                        HitEvent(
                            v="BD",
                            vel=94,
                            time_sec=round(u + (sub - 1) * step, 4),
                            confidence=0.72,
                        )
                    )
                b.grid_16[4 * k : 4 * k + 4] = [[], [], [], []]
                b.tuplets.append(TupletGroup(beat=k, division=8, hits=hits))
        b.tuplets.sort(key=lambda g: g.beat)


def refine_articulations(bars, audio, click, body, ev, mix, sr):
    if ev.available:
        _ghosts(bars, audio, ev, mix, sr)
        _rides(bars,audio,ev,mix,sr)
    if mix is not None:
        _wash(bars,audio,sr)
    _double_kicks(bars,click,body,sr)


def _on_grid(hit, t, family, ev, mix):
    """A quantized slot alone is not evidence of a coincident transient."""
    return (hit.time_sec is not None and abs(hit.time_sec - t) <= .020
            and min(abs(model.peak_time(t, family) - t) for model in (ev, mix)) <= .020)


def _snare_dynamics(slots, y, sr, ev, mix):
    # A median over the entire snare stem can itself represent soft strokes.
    # Anchor the upper register using detected hits, including rim accents.
    notes = [(b, t, slot, e, _level(y, sr, t))
             for b, t, slot in slots for e in slot if e.v in {"SD", "SG", "SR"}]
    levels = [db for _, t, _, _, db in notes if ev.at(t, "SD") >= .12 and db > -65]
    if len(levels) < 32:
        return
    median, accent = np.percentile(levels, [50, 90])
    if accent < -48:
        return
    for b, t, slot, hit, db in notes:
        if hit.v == "SR" or ev.at(t, "TT") >= .35 or mix.at(t, "SD") < .08:
            continue
        if hit.v == "SD":
            if accent - median < 12 or ev.at(t, "SD") < .12:
                continue
            gap = accent - db
            rise = _level(y, sr, t, -.012, .026) - _level(y, sr, t, -.065, -.028)
            # Just above the quiet register, require an isolated offbeat with
            # a sharp attack, independent snare support and no competing tom.
            quiet_offbeat = (12 <= gap <= 15 and t not in b.beat_times and len(slot) == 1
                             and rise >= 20 and min(ev.at(t, "SD"), mix.at(t, "SD")) >= .4
                             and max(ev.at(t, "TT"), mix.at(t, "TT")) < .2
                             and _on_grid(hit, t, "SD", ev, mix))
            if not (quiet_offbeat or (15 < gap < 30 and rise >= 10)):
                continue
            hit.v = "SG"
            hit.vel = min(55, max(30, round(hit.vel * .47)))
            reason = "小鼓弱音"
        else:
            if len(b.beat_times) != 4 or t not in b.beat_times[1::2]:
                continue
            voices = {e.v for e in slot}
            rise = _level(y, sr, t, -.012, .026) - _level(y, sr, t, -.065, -.028)
            reinforced = ("BD" in voices and voices & CYMBALS and db > accent - 12
                          and ev.at(t, "SD") >= .08 and rise >= 12)
            # A missing cymbal need not invalidate a strong backbeat. Do not
            # promote deliberately soft strokes or rely on kick bleed alone.
            clear_attack = (hit.vel >= 65 and db > accent - 10 and rise >= 15
                            and min(ev.at(t, "SD"), mix.at(t, "SD")) >= .4
                            and max(ev.at(t, "TT"), mix.at(t, "TT")) < .25
                            and _on_grid(hit, t, "SD", ev, mix))
            if not (reinforced or clear_attack):
                continue
            hit.v = "SD"
            hit.vel = max(76, hit.vel)
            reason = "小鼓重拍"
        hit.confidence = min(.72, hit.confidence)
        _mark(b, t, hit.v, reason)


def _ride_continuity(slots, audio, sr, ev, mix):
    # Freeze anchors before classification so a correction cannot seed another.
    anchors = sorted(t for _, t, slot in slots if any(e.v in ("RD", "RB") for e in slot))
    crashes = [(b, t, slot, e) for b, t, slot in slots for e in slot if e.v == "CR"]
    if not crashes or len(anchors) < 8 or len(anchors) <= len(crashes):
        return
    typical = np.median([_level(audio["ride"], sr, t) for t in anchors])
    tails = {}
    accepted = []
    for b, t, slot, hit in crashes:
        if t == b.start_sec or any(e.v == "BD" for e in slot):
            continue
        i = bisect_left(anchors, t)
        window = min(1.5, 3 * (b.end_sec - b.start_sec) / len(b.beat_times))
        if not 0 < i < len(anchors) or max(t - anchors[i-1], anchors[i] - t) > window:
            continue
        if min(ev.at(t, "CY"), mix.at(t, "CY")) < .55:
            continue
        ride = _level(audio["ride"], sr, t)
        crash = audio["crash"]
        if ride <= max(-60, typical - 12):
            continue
        rise = _level(crash, sr, t, -.012, .026) - _level(crash, sr, t, -.065, -.028)
        # A faint crash stem or a decaying wash with clear ride/hat separation.
        crash_db = _level(crash, sr, t)
        if rise >= 3:
            # A relative rise out of near-silence can be separation leakage.
            # Keep ambiguous accents when the measured onset misses the grid.
            beat = (b.end_sec - b.start_sec) / len(b.beat_times)
            if not (crash_db < min(-65, ride - 20) and ride > -55
                    and max(t - anchors[i-1], anchors[i] - t) <= 2 * beat
                    and min(ev.at(t, "CY"), mix.at(t, "CY")) >= .65
                    and _on_grid(hit, t, "CY", ev, mix)):
                continue
        if crash_db >= -55:
            if rise >= 0 or ride < _level(audio["hh"], sr, t) + 12:
                continue
            if crash_db > ride:
                # A louder wash can mask a real accent. Require another such
                # stroke on the same beat of a nearby bar before changing it.
                if t not in b.beat_times:
                    continue
                key = (len(b.beat_times), b.beat_times.index(t), frozenset(e.v for e in slot))
                tails.setdefault(key, []).append((b, t, hit))
                continue
        accepted.append((b, t, hit))
    for group in tails.values():
        for i, (b, t, hit) in enumerate(group):
            if any(0 < abs(other.bar - b.bar) <= 2
                   for other, _, _ in group[max(0, i-1):i+2]):
                accepted.append((b, t, hit))
    for b, t, hit in accepted:
        hit.v = "RD"
        hit.vel = min(92, hit.vel)
        hit.confidence = min(.72, hit.confidence)
        _mark(b, t, "RD", "Ride 連續擊與 Crash 尾音")


def refine_dynamics(bars, audio, ev, mix, sr):
    """Revoice existing hits on the final grid, including tuplets."""
    if mix is None or not mix.available or not ev.available:
        return
    slots = [(b, t, s) for b, t, s in _slots(bars) if s and not b.tempo_edit]
    _snare_dynamics(slots, audio["snare"], sr, ev, mix)
    _ride_continuity(slots, audio, sr, ev, mix)
