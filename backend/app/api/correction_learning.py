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


def strengths(bar):
    """Store pre-edit MIDI velocities for articulation matching, never audio."""
    if bar.is_tacet:
        return {}
    beats = {group.beat: group.hits for group in bar.tuplets}
    result = {}
    for n in range(len(bar.beat_times)):
        slots = beats.get(n, bar.grid_16[4*n:4*n+4])
        for pos, slot in enumerate(slots):
            for e in slot:
                if e.v in {"SD", "SG", "SR", "RD", "RB", "CR", "CR2"}:
                    result[f"{n}/{len(slots)}/{pos}/{e.v}"] = e.vel
    return result


def _compatible(row, key, old, new, levels):
    if row.get("schema") != 2 or len(old - new) != 1 or len(new - old) != 1:
        return True
    beat, div, pos = key
    token = f"{beat}/{div}/{pos}/{next(iter(old - new))}"
    if token not in levels:
        return True
    previous = row.get("strengths")
    value = previous.get(token) if isinstance(previous, dict) else None
    return type(value) is int and abs(value - levels[token]) <= 12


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


def _examples(folder, score):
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
                if (not isinstance(row, dict) or type(row.get("bar")) is not int
                        or row.get("edition") != meta.get("score_edition", "single")):
                    continue
                number = row["bar"]
                # Legacy edits have no feel fingerprint. Keep them revision-local.
                if row.get("schema") != 2 and row.get("pipeline_rev") != meta.get("pipeline_rev"):
                    rows.pop(number, None)
                    continue
                prior = rows.get(number)
                # Fold a continuous chain into one net vote, including undo.
                if (prior and prior.get("after") == row.get("before")
                        and all(prior.get(k) == row.get(k)
                                for k in ("schema", "start_sec", "end_sec", "beat_times", "feel"))):
                    row["before"] = prior.get("before")
                    row["strengths"] = prior.get("strengths")
                rows[number] = row
            except (ValueError, UnicodeError):
                continue
    return rows


def _confirmed(row, source):
    """Carry saved edits across engine upgrades only on the same unchanged bar."""
    if row.get("beat_times") != source.beat_times or row.get("after") != grid(source):
        return False
    if row.get("schema") == 2:
        return (row.get("start_sec") == source.start_sec and row.get("end_sec") == source.end_sec
                and row.get("feel") == source.feel)
    return True


def _matches_beat(original, query, key, changed):
    # Only revoice an existing stroke when surrounding beats differ.
    if (len(changed) != 2 or not (changed <= {"SD", "SG", "SR"}
                                  or changed <= {"RD", "RB", "CR", "CR2"})):
        return False
    beat = key[0]
    context = {k: v for k, v in original.items() if k[0] == beat}
    return (sum(map(len, context.values())) >= 3
            and context == {k: v for k, v in query.items() if k[0] == beat})


def _features(pattern):
    return {(key, v) for key, slot in pattern.items() for v in slot}


def suggest(folder, score, target):
    """One vote per other bar. Ignore stale labels and abstain on disagreement."""
    query = _pattern(grid(target))
    if not query:
        return []
    bars = {b.bar: b for b in score.bars}
    votes = defaultdict(lambda: defaultdict(list))
    examples = _examples(folder, score)
    protected = set()
    features = _features(query)
    levels = strengths(target)
    for num, row in examples.items():
        source = bars.get(num)
        if (not source or source.feel != target.feel or not _confirmed(row, source)
                or len(source.beat_times) != len(target.beat_times)
                or abs(source.local_bpm - target.local_bpm) > .12 * target.local_bpm):
            continue
        try:
            original = _pattern(row["before"])
            edited = _pattern(row["after"])
        except (KeyError, TypeError, ValueError):
            continue
        if num == target.bar:
            protected = {k for k in query if original.get(k) != query[k]}
            continue
        if original.keys() != edited.keys():
            continue
        a = _features(original)
        similar = (original.keys() == query.keys() and len(a & features) >= 3
                   and len(a & features) >= .8 * len(a | features))
        for key, old in original.items():
            new = edited[key]
            changed = old ^ new
            if old != query.get(key) or not changed or not changed <= {
                "SG", "SD", "SR", "BD", "HH", "HO", "HS", "HF", "RD", "RB", "CR", "CR2"
            }:
                continue
            if (len(changed) > 2 or len(new & UPPER_VOICES) > 2 or len(new & LOWER_VOICES) > 2
                    or len(new & CYMBALS) > 1 or len(new & {"SG", "SD", "SR"}) > 1):
                continue
            if not _compatible(row, key, old, new, levels):
                continue
            if similar or (len(old) == len(new) and _matches_beat(original, query, key, changed)):
                votes[key][new].append(num)
    results = []
    for (beat,div,pos),choices in sorted(votes.items()):
        if len(choices) != 1 or (beat, div, pos) in protected:
            continue
        new,examples = next(iter(choices.items()))
        old = query[beat,div,pos]
        if len(examples)>=2:
            results.append(dict(beat=beat,division=div,slot=pos,add=sorted(new-old),
                                remove=sorted(old-new),examples=sorted(examples)))
    return results[:8]
