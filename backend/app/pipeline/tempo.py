"""Tempo directions are derived from the audible grid, never from a clipped BPM curve."""
from statistics import median

from app.models.score import BarData, BeatPoint, ScoreDocument, TempoMark


def intervals(bar: BarData):
    return [v-u for u,v in zip(bar.beat_times, bar.beat_times[1:] + [bar.end_sec])]


def _close(x, y, tolerance=.035):
    return abs(x-y) <= tolerance*y


def detect(bars: list[BarData], factor=60.0):
    """One direction per bar. Ambiguous grid jumps are cues to inspect, not instructions."""
    if not bars:
        return {}
    rates = [[factor/d for d in intervals(b)] for b in bars]
    speeds = [len(rr)*factor/(b.end_sec-b.start_sec) for b,rr in zip(bars,rates)]
    marks = {}
    base = speeds[0]
    # A pickup or clipped first bar must not set the tempo for the entire song.
    if (len(speeds) >= 4 and _close(base, speeds[1], .075)
            and all(_close(x, speeds[1], .025) for x in speeds[2:4])):
        base = median(speeds[1:4])
    def put(i, kind, bpm, uncertain=False, beat=1):
        marks[i] = TempoMark(kind=kind, bpm=round(bpm,1), beat=beat,
                             source="review" if uncertain else "auto")
    put(0,"start",base)
    n = len(bars)
    # Exclude a truncated final measure from trend fitting.
    limit = n
    if n >= 3 and not _close(speeds[-1], speeds[-2], .09):
        limit -= 1
    i = 1
    level = base
    suspect = False
    while i < limit:
        x = speeds[i]
        prev = speeds[i-1]
        # Require several consecutive, same-direction moves. A step and a
        # small amount of jitter on either side must not become a ramp.
        sign = 1 if x > prev else -1
        j = i
        while j < limit and .009*speeds[j-1] <= sign*(speeds[j]-speeds[j-1]) <= .08*speeds[j-1]:
            j += 1
        if (j-i >= 3 and not _close(speeds[j-1],prev,.06)
                and not any(b.is_tacet for b in bars[i-1:j])
                and all(_close(r, speeds[k], .12) for k in range(i-1,j) for r in rates[k])):
            suspect = False
            level = speeds[j-1]
            put(i,"accel" if sign>0 else "rit",level)
            put(j-1, "return" if _close(level,base,.018) else "step",level)
            i = j
            continue
        # A stable new plateau can begin halfway through a measure.
        rr = rates[i]
        following = speeds[i+1:min(i+4,limit)]
        if (following and not _close(following[0],level,.07)
                and not any(b.is_tacet for b in bars[i:i+3])
                and all(_close(r, following[0], .075) for row in rates[i+1:i+3] for r in row)):
            new = following[0]
            for k in range(1,len(rr)):
                if (all(_close(v,level) for v in rr[:k]) and all(_close(v,new) for v in rr[k:])
                        and len(following)>=2 and _close(following[1],new)):
                    put(i,"return" if _close(new,base,.018) else "step",rr[k],beat=k+1)
                    suspect = False
                    level = new
                    break
            if i in marks:
                i += 1
                continue
        tail = speeds[i:min(i+3,limit)]
        # Two clean measures can be a real break. A single jump is review-only.
        pair = tail[:2]
        short = (len(pair)==2 and _close(pair[0],pair[1],.012)
                 and all(_close(v, pair[0], .018) for row in rates[i:i+2] for v in row))
        stable = len(tail)==3 and all(_close(v,x) for v in tail)
        width = 3 if stable else 2
        target = median(tail[:width])
        # Brief 3:2 or half/double tracking switches are ambiguous even
        # when the tracker produces perfectly even intervals.
        alias = any(_close(target/level, ratio, .025) for ratio in (.5, 2/3, 1.5, 2))
        sustained = (i+4 <= limit and all(_close(v,target) for v in speeds[i:i+4])
                     and not any(b.is_tacet for b in bars[i:i+4]))
        tolerance = .035 if short else .045
        if (stable or short) and not _close(x,level,tolerance) and not _close(target,level,tolerance):
            trouble = (((alias or not _close(target,level,.40)) and not sustained
                        and not _close(target,base,.018))
                       or any(not _close(v,speeds[k],.15) for k in range(i,i+width) for v in rates[k])
                       or any(b.is_tacet for b in bars[i:i+width]))
            # An uncertain plateau must never become the baseline. Retry on
            # the next bar so a real change after silence is still detected.
            if not trouble:
                put(i,"return" if _close(target,base,.018) else "step",target)
                level = target
            elif not suspect:
                put(i,"step",x,True)
            suspect = trouble
        elif not _close(x,level,.075) and not _close(x,prev,.05):
            put(i,"step",x,True)
            suspect = True
        elif suspect and _close(x,level):
            suspect = False
        i += 1
    return marks


def _retime(b, factor):
    """Only change interior beats. Audio and every other bar stay anchored."""
    edit = b.tempo_edit
    if not edit or edit.kind=="hide":
        return
    k = edit.beat-1
    if k>=len(b.beat_times):
        raise ValueError("變速點超出小節拍數")
    if edit.bpm is None:
        return
    spans = intervals(b)
    wanted = factor/edit.bpm
    if edit.kind in ("accel","rit"):
        # A linear change of beat duration integrates to the fixed bar end.
        count = len(spans)-k
        first = 2*sum(spans[k:])/count-wanted
        if count<2 or (wanted-first)*(1 if edit.kind=="rit" else -1)<=0:
            raise ValueError("漸變至少兩拍，目標速度須符合漸快或漸慢方向")
        spans[k:] = [first+(wanted-first)*j/(count-1) for j in range(count)]
    else:
        rest = sum(spans)-spans[k]
        if rest<=0:
            raise ValueError("單拍小節無法固定首尾調整")
        ratio = (sum(spans)-wanted)/rest
        spans = [wanted if j==k else d*ratio for j,d in enumerate(spans)]
    if any(not factor/400<=d<=factor/20 for d in spans):
        raise ValueError("固定小節首尾時超出 20–400 BPM，請調整速度")
    b.original_beats = list(b.beat_times)
    b.beat_times = [b.start_sec + sum(spans[:j]) for j in range(len(spans))]


def refresh(score: ScoreDocument):
    factor = 60*4/int(score.meta.time_signature.split("/")[1])
    bars = score.bars
    if not bars:
        return
    marks = detect(bars, factor)
    points = []
    for i,b in enumerate(bars):
        b.tempo_mark = marks.get(i)
        rates = [factor/d for d in intervals(b)]
        b.local_bpm = round(len(rates)*factor/(b.end_sec-b.start_sec),1)
        edit = b.tempo_edit
        if edit:
            b.tempo_mark = None if edit.kind=="hide" else TempoMark(
                kind=edit.kind, beat=edit.beat, source="manual",
                bpm=round(edit.bpm or rates[edit.beat-1],1))
        # Keep existing transcription flags when resolving a tempo question.
        reason = "疑似變速，請核對拍距"
        parts = [v for v in b.review_reason.split(" / ") if v]
        if reason in parts:
            parts.remove(reason)
            if not parts:
                b.needs_review = False
        if b.tempo_mark and b.tempo_mark.source=="review":
            parts.append(reason)
            b.needs_review = True
        b.review_reason = " / ".join(parts)
        points.extend(BeatPoint(bar=b.bar,beat=k+1,time_sec=t,is_downbeat=k==0,
                                local_bpm=round(rates[k],1)) for k,t in enumerate(b.beat_times))
    score.beats = points
    active = [b.local_bpm for b in bars[:-1] if not b.is_tacet] or [b.local_bpm for b in bars]
    score.meta.primary_bpm = round(median(active),1)
    score.meta.double_time_bpm = round(score.meta.primary_bpm*2,1)
    score.meta.bpm_range = (min(active),max(active))
    for sec in score.sections:
        group = bars[sec.start_bar-1:sec.end_bar]
        if group:
            sec.avg_bpm = round(sum(len(b.beat_times) for b in group)*factor /
                                sum(b.end_sec-b.start_sec for b in group),1)


def apply_edits(current: ScoreDocument, score: ScoreDocument):
    changed = False
    for old,b in zip(current.bars,score.bars,strict=True):
        # Derived fields are server-owned, including the undo anchor.
        b.original_beats = old.original_beats
        b.tempo_mark = old.tempo_mark
        b.local_bpm = old.local_bpm
        if old.tempo_edit != b.tempo_edit:
            changed = True
            b.beat_times = list(old.original_beats or old.beat_times)
            b.original_beats = None
            _retime(b,60*4/int(score.meta.time_signature.split("/")[1]))
    if changed:
        refresh(score)


def display_bpm(value):
    # Positive BPM, with the same half-up rule as Math.round in the UI.
    return int(value + .5)


def label(mark):
    direction = {"start":"","step":"","accel":"accel. → ","rit":"rit. → ","return":"a tempo "}[mark.kind]
    return f'{"? " if mark.source=="review" else ""}{direction}BPM {display_bpm(mark.bpm)}'
