"""Local instance-based learning from confirmed edits in the same song/edition."""
from collections import defaultdict
import json

from app.models.score import LOWER_VOICES, UPPER_VOICES
from app.pipeline.recovery import CYMBALS


def grid(bar):
    return {
        "is_tacet": bar.is_tacet,
        "grid_16": [[e.v for e in slot] for slot in bar.grid_16],
        "tuplets": [
            {"beat": tg.beat, "division": tg.division, "hits": [[e.v for e in slot] for slot in tg.hits]}
            for tg in bar.tuplets
        ],
    }


def _pattern(doc):
    if doc["is_tacet"]:
        return {}
    beats = {group["beat"]: group for group in doc["tuplets"]}
    result = {}
    for n in range(len(doc["grid_16"])//4):
        slots = beats[n]["hits"] if n in beats else doc["grid_16"][4*n:4*n+4]
        for pos,slot in enumerate(slots):
            result[n,len(slots),pos] = frozenset(slot)
    return result


def _examples(folder, score, bar):
    log = folder / "corrections.jsonl"
    if not log.is_file() or log.is_symlink():
        return {}
    meta = score.meta.models_used
    rows = {}
    with log.open("rb") as stream:
        # Bound I/O and never parse a partial first record.
        if log.stat().st_size > 2**21:
            stream.seek(-2**21, 2)
            stream.readline()
        for line in stream:
            try:
                row = json.loads(line)
                if (isinstance(row,dict) and row.get("edition") == meta.get("score_edition","single")
                        and row.get("pipeline_rev") == meta.get("pipeline_rev")
                        and type(row.get("bar")) is int and row["bar"] != bar):
                    rows[row["bar"]] = row
            except (ValueError, UnicodeError):
                continue
    return rows


def suggest(folder, score, target):
    """One vote per other bar. Ignore stale labels and abstain on disagreement."""
    query = _pattern(grid(target))
    if not query:
        return []
    bars = {b.bar:b for b in score.bars}
    votes = defaultdict(lambda: defaultdict(list))
    for num,row in _examples(folder, score, target.bar).items():
        source = bars.get(num)
        if (not source or source.feel != target.feel or source.beat_times != row.get("beat_times")
                or row.get("after") != grid(source)
                or abs(source.local_bpm-target.local_bpm) > .12*target.local_bpm):
            continue
        try:
            original = _pattern(row["before"])
            edited = _pattern(row["after"])
        except (KeyError, TypeError, ValueError):
            continue
        if original.keys()!=query.keys() or edited.keys()!=query.keys():
            continue
        features = lambda pattern: {(key,v) for key,slot in pattern.items() for v in slot}
        a,b = features(original),features(query)
        if len(a & b)<3 or len(a & b) < .8*len(a | b):
            continue
        for key,old in original.items():
            new = edited[key]
            changed = old ^ new
            if old!=query[key] or not changed or not changed <= {"SG","SD","SR","BD","HH","HO","HS","HF","RD","RB","CR","CR2"}:
                continue
            if (len(changed)>2 or len(new & UPPER_VOICES)>2 or len(new & LOWER_VOICES)>2
                    or len(new & CYMBALS)>1 or len(new & {"SG","SD","SR"})>1):
                continue
            votes[key][new].append(num)
    results = []
    for (beat,div,pos),choices in sorted(votes.items()):
        if len(choices)!=1:
            continue
        new,examples = next(iter(choices.items()))
        old = query[beat,div,pos]
        if len(examples)>=2:
            results.append(dict(beat=beat,division=div,slot=pos,add=sorted(new-old),
                                remove=sorted(old-new),examples=sorted(examples)))
    return results[:8]
